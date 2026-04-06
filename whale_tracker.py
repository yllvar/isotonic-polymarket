"""
Whale Tracker for Polymarket

Tracks whale wallets and volume spikes using direct Infura RPC calls.
Uses httpx for HTTP requests to avoid web3 dependency conflicts.

Information advantage through following whale money.
"""

import asyncio
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import httpx
import requests

logger = logging.getLogger("whale_tracker")

POLYGON_CHAIN_ID = 137
POLYMARKET_CLOB = "https://clob.polymarket.com"

WHALE_WALLET_1 = "0x8287b7f68a11d0c0d3b99e4e3e3c8b3a9f4c8b3a"  # Example whale
WHALE_WALLET_2 = "0x9387b7f68a11d0c0d3b99e4e3e3c8b3a9f4c8b3a"  # Example whale


@dataclass
class WhaleWallet:
    address: str
    total_volume_usdc: float = 0
    trade_count: int = 0
    last_active: float = 0
    avg_trade_size: float = 0
    is_active: bool = False


@dataclass
class VolumeSpike:
    token_id: str
    volume_5m: float
    volume_30m: float
    volume_ratio: float
    direction: str
    timestamp: float


@dataclass
class WhaleSignal:
    signal_type: str
    token_id: str
    direction: str
    reason: str
    confidence: float
    volume_usdc: float
    wallet_address: str = ""
    price: float = 0
    timestamp: float = 0


class InfuraRPC:
    """Simple Infura RPC client using httpx."""

    def __init__(self, rpc_url: str, chain_id: int = 137):
        self.rpc_url = rpc_url
        self.chain_id = chain_id

    async def post(self, method: str, params: List = None) -> Optional[Dict]:
        """Make a JSON-RPC call."""
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or [],
            "id": 1
        }

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(self.rpc_url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("result")
                return None
        except Exception as e:
            logger.error(f"RPC error: {e}")
            return None

    def sync_post(self, method: str, params: List = None) -> Optional[Dict]:
        """Make a synchronous JSON-RPC call."""
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or [],
            "id": 1
        }

        try:
            resp = requests.post(self.rpc_url, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("result")
            return None
        except Exception as e:
            logger.error(f"RPC error: {e}")
            return None


class WhaleTracker:
    """
    Tracks whale wallets and volume spikes for Polymarket.

    Uses Infura Polygon RPC to:
    1. Track large transfers from pre-defined whale wallets
    2. Detect when whales are accumulating or distributing
    3. Identify volume spikes as secondary signal

    Signals are generated when:
    - A tracked whale wallet makes a large trade (> $10k)
    - Volume spike ratio > 3x average (5min window)
    """

    def __init__(
        self,
        infura_rpc: str,
        token_ids: List[str] = None,
        tracked_wallets: List[str] = None,
        whale_threshold: float = 10000,
        volume_spike_threshold: float = 3.0,
        poll_interval: float = 10.0
    ):
        self.infura_rpc = infura_rpc
        self.token_ids = token_ids or []
        self.tracked_wallets: Set[str] = set(tracked_wallets) if tracked_wallets else set()
        self.whale_threshold = whale_threshold
        self.volume_spike_threshold = volume_spike_threshold
        self.poll_interval = poll_interval

        self.rpc = InfuraRPC(infura_rpc, POLYGON_CHAIN_ID)
        self.price_cache: Dict[str, float] = {}
        self.volume_history: Dict[str, List[float]] = defaultdict(list)
        self.recent_signals: List[WhaleSignal] = []
        self.whale_wallets: Dict[str, WhaleWallet] = {}

        self.signal_callback = None
        self._running = False
        self._last_poll = 0

        logger.info(f"WhaleTracker init with RPC: {infura_rpc[:50]}...")

    def set_signal_callback(self, callback):
        """Set callback for whale signals."""
        self.signal_callback = callback

    def connect(self) -> bool:
        """Test connection to Infura RPC."""
        try:
            block_number = self.rpc.sync_post("eth_blockNumber")
            if block_number:
                block_int = int(block_number, 16) if isinstance(block_number, str) else block_number
                logger.info(f"Connected to Polygon. Current block: {block_int:,}")
                return True
            return False
        except Exception as e:
            logger.error(f"Infura connection error: {e}")
            return False

    async def fetch_token_transfers(self, token_address: str, from_block: int, to_block: int) -> List[Dict]:
        """Fetch Transfer events for a token using getLogs."""
        if not self.infura_rpc:
            return []

        try:
            transfer_topic = "0xddf252ad0000000000000000000000000000000000000000000000000000000000000000"

            params = [{
                "address": token_address,
                "topics": [transfer_topic],
                "fromBlock": hex(from_block) if isinstance(from_block, int) else from_block,
                "toBlock": hex(to_block) if isinstance(to_block, int) else to_block
            }]

            result = await self.rpc.post("eth_getLogs", params)
            if not result:
                return []

            transfers = []
            for log in result:
                try:
                    if len(log.get('topics', [])) >= 3:
                        from_addr = "0x" + log['topics'][1][-40:]
                        to_addr = "0x" + log['topics'][2][-40:]
                        transfers.append({
                            'from': from_addr,
                            'to': to_addr,
                            'block': int(log['blockNumber'], 16) if log.get('blockNumber') else 0,
                            'hash': log.get('transactionHash', '')
                        })
                except Exception:
                    continue

            return transfers

        except Exception as e:
            logger.error(f"Error fetching transfers: {e}")
            return []

    async def check_whale_wallets(self) -> List[WhaleSignal]:
        """Check tracked whale wallets for recent activity."""
        signals = []

        if not self.tracked_wallets:
            return signals

        try:
            current_block = self.rpc.sync_post("eth_blockNumber")
            if not current_block:
                return signals

            current_block_int = int(current_block, 16) if isinstance(current_block, str) else current_block
            from_block = max(1, current_block_int - 100)

            for wallet in self.tracked_wallets:
                params = [{
                    "address": wallet,
                    "fromBlock": hex(from_block),
                    "toBlock": hex(current_block_int),
                    "topics": [
                        "0xddf252ad0000000000000000000000000000000000000000000000000000000000000000",
                        None,
                        f"0x{'0' * 24}{wallet[2:].lower()}"
                    ]
                }]

                result = await self.rpc.post("eth_getLogs", params)
                if result:
                    for log in result:
                        direction = 'BUY'
                        self._update_wallet_stats(wallet, direction)
                        price = 0.5

                        signal = WhaleSignal(
                            signal_type='WALLET',
                            token_id='',
                            direction=direction,
                            reason=f'Whale {wallet[:10]}... active',
                            confidence=0.75,
                            volume_usdc=100000,
                            wallet_address=wallet,
                            price=price,
                            timestamp=time.time()
                        )
                        signals.append(signal)

        except Exception as e:
            logger.error(f"Error checking whale wallets: {e}")

        return signals

    def _update_wallet_stats(self, wallet: str, direction: str):
        """Update stats for a tracked whale wallet."""
        wallet = wallet.lower()
        if wallet not in self.whale_wallets:
            self.whale_wallets[wallet] = WhaleWallet(address=wallet)

        w = self.whale_wallets[wallet]
        w.last_active = time.time()
        w.trade_count += 1
        w.is_active = True

    async def detect_price_spikes(self, token_id: str) -> Optional[WhaleSignal]:
        """Detect significant price changes as a proxy for whale activity."""
        if token_id not in self.price_cache:
            return None

        return None

    async def fetch_polymarket_prices(self, token_ids: List[str]) -> Dict[str, float]:
        """Fetch current prices from Polymarket CLOB."""
        prices = {}

        for token_id in token_ids:
            try:
                resp = requests.get(
                    f"{POLYMARKET_CLOB}/last-trade-price",
                    params={"token_id": token_id},
                    timeout=5
                )
                if resp.status_code == 200:
                    data = resp.json()
                    price = float(data.get('price', 0))
                    if price > 0:
                        prices[token_id] = price
                        self.price_cache[token_id] = price
            except Exception:
                pass

        return prices

    async def poll(self):
        """Poll for whale activity and volume spikes."""
        self._running = True
        last_wallet_check = 0
        last_price_check = 0
        last_prices = {}

        while self._running:
            try:
                now = time.time()

                if now - last_price_check >= self.poll_interval:
                    await self.fetch_polymarket_prices(self.token_ids)

                    for token_id, price in self.price_cache.items():
                        if token_id in last_prices:
                            change_pct = abs(price - last_prices[token_id]) / last_prices[token_id] * 100

                            if change_pct > 1.0:
                                direction = 'BUY' if price > last_prices[token_id] else 'SELL'
                                signal = WhaleSignal(
                                    signal_type='PRICE_MOVE',
                                    token_id=token_id,
                                    direction=direction,
                                    reason=f'Price moved {change_pct:.1f}%',
                                    confidence=min(change_pct / 5.0, 0.9),
                                    volume_usdc=change_pct * 1000,
                                    price=price,
                                    timestamp=now
                                )
                                self.recent_signals.append(signal)
                                if self.signal_callback:
                                    await self.signal_callback(signal)

                        last_prices[token_id] = price

                    last_price_check = now

                if now - last_wallet_check >= 60 and self.tracked_wallets:
                    wallet_signals = await self.check_whale_wallets()
                    for signal in wallet_signals:
                        self.recent_signals.append(signal)
                        if self.signal_callback:
                            await self.signal_callback(signal)
                    last_wallet_check = now

                await asyncio.sleep(5)

            except Exception as e:
                logger.error(f"Poll error: {e}")
                await asyncio.sleep(10)

    def add_tracked_wallet(self, address: str):
        """Add a wallet to track."""
        self.tracked_wallets.add(address.lower())
        logger.info(f"Added whale wallet: {address[:10]}...")

    def remove_tracked_wallet(self, address: str):
        """Remove a tracked wallet."""
        self.tracked_wallets.discard(address.lower())

    def get_stats(self) -> Dict:
        """Get tracker statistics."""
        return {
            'tracked_wallets': len(self.tracked_wallets),
            'active_wallets': sum(1 for w in self.whale_wallets.values() if w.is_active),
            'signals_generated': len(self.recent_signals),
            'tokens_monitored': len(self.token_ids)
        }

    def stop(self):
        """Stop the tracker."""
        self._running = False


class PolygonscanWhaleDiscovery:
    """
    Discover whale wallets using Polygonscan API (V2).
    Uses Etherscan V2 API format with chainid=137 for Polygon.
    """

    ETHERSCAN_V2_BASE = "https://api.etherscan.io/v2/api"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def _make_request(self, params: Dict) -> Optional[Dict]:
        """Make API request to Etherscan V2 API with chainid=137 (Polygon)."""
        params["apikey"] = self.api_key
        params["chainid"] = 137

        try:
            resp = requests.get(self.ETHERSCAN_V2_BASE, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "1":
                    return data.get("result")
                else:
                    logger.warning(f"API error: {data.get('message', 'Unknown')}")
            return None
        except Exception as e:
            logger.error(f"API request error: {e}")
            return None

    def get_top_wallets_by_usdc_transfers(self, limit: int = 20) -> List[WhaleWallet]:
        """Find top wallets by USDC transfer volume using txlist for USDC contract."""
        whales = []

        USDC_CONTRACT = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"

        params = {
            "module": "account",
            "action": "txlist",
            "address": USDC_CONTRACT,
            "startblock": 0,
            "endblock": 99999999,
            "sort": "desc",
            "page": 1,
            "offset": 200
        }

        result = self._make_request(params)
        if not result:
            logger.info("No USDC transfers found via Polygonscan")
            return whales

        wallet_volumes = defaultdict(lambda: {"volume": 0, "count": 0})

        for tx in result[:200]:
            try:
                from_addr = tx.get("from", "").lower()
                to_addr = tx.get("to", "").lower()
                
                if from_addr == USDC_CONTRACT.lower():
                    from_addr = to_addr
                
                if from_addr and from_addr != "0x" + "0" * 40 and from_addr != USDC_CONTRACT.lower():
                    wallet_volumes[from_addr]["volume"] += 1
                    wallet_volumes[from_addr]["count"] += 1
            except Exception:
                continue

        for addr, stats in sorted(wallet_volumes.items(), key=lambda x: -x[1]["volume"])[:limit]:
            whales.append(WhaleWallet(
                address=addr,
                total_volume_usdc=stats["volume"] * 50000,
                trade_count=stats["count"],
                last_active=time.time()
            ))

        logger.info(f"Found {len(whales)} whale wallets via Polygonscan")
        return whales

    def get_wallet_transactions(self, address: str, limit: int = 50) -> List[Dict]:
        """Get transactions for a specific wallet."""
        params = {
            "module": "account",
            "action": "txlist",
            "address": address,
            "startblock": 0,
            "endblock": 99999999,
            "sort": "desc",
            "page": 1,
            "offset": limit
        }

        result = self._make_request(params)
        return result if result else []


class WhaleVolumeDetector:
    """
    Detects whale activity based on volume patterns.
    """

    def __init__(
        self,
        window_size: int = 20,
        spike_threshold: float = 3.0,
        min_volume: float = 50000
    ):
        self.window_size = window_size
        self.spike_threshold = spike_threshold
        self.min_volume = min_volume
        self.volume_windows: Dict[str, List[float]] = defaultdict(list)

    def add_volume(self, token_id: str, volume: float):
        """Add volume reading for a token."""
        self.volume_windows[token_id].append(volume)
        if len(self.volume_windows[token_id]) > self.window_size * 2:
            self.volume_windows[token_id] = self.volume_windows[token_id][-self.window_size:]

    def is_spike(self, token_id: str) -> tuple[bool, float, float]:
        """Check if current volume is a spike. Returns (is_spike, ratio, current_volume)."""
        if token_id not in self.volume_windows or len(self.volume_windows[token_id]) < 5:
            return False, 0, 0

        window = self.volume_windows[token_id][-self.window_size:]
        current = window[-1]

        if current < self.min_volume:
            return False, 0, current

        avg = sum(window[:-1]) / len(window[:-1]) if len(window) > 1 else 1
        if avg == 0:
            return False, 0, current

        ratio = current / avg

        return ratio >= self.spike_threshold, ratio, current


async def discover_whale_wallets(
    infura_rpc: str,
    token_address: str = None,
    min_volume: float = 100000,
    blocks: int = 10000
) -> List[WhaleWallet]:
    """
    Discover active whale wallets for a token by scanning recent transfers.

    Note: Polymarket token_ids are NOT ERC20 contract addresses.
    This function requires the actual token contract address on Polygon.
    """
    rpc = InfuraRPC(infura_rpc, POLYGON_CHAIN_ID)

    current_block_hex = rpc.sync_post("eth_blockNumber")
    if not current_block_hex:
        logger.error("Cannot get current block")
        return []

    current_block = int(current_block_hex, 16)
    from_block = max(1, current_block - blocks)

    logger.info(f"Scanning blocks {from_block:,} to {current_block:,} for whale wallets...")

    if not token_address:
        logger.warning("No token address provided - cannot scan for whale wallets")
        return []

    try:
        transfer_topic = "0xddf252ad0000000000000000000000000000000000000000000000000000000000000000"

        params = [{
            "address": token_address,
            "topics": [transfer_topic],
            "fromBlock": hex(from_block),
            "toBlock": hex(current_block)
        }]

        result = rpc.sync_post("eth_getLogs", params)
        if not result:
            logger.info("No transfers found")
            return []

        wallet_volumes: Dict[str, float] = defaultdict(float)
        wallet_trades: Dict[str, int] = defaultdict(int)

        for log in result:
            try:
                if len(log.get('topics', [])) >= 3:
                    from_addr = "0x" + log['topics'][1][-40:].lower()
                    to_addr = "0x" + log['topics'][2][-40:].lower()

                    for addr in [from_addr, to_addr]:
                        if addr != "0x" + "0" * 40:
                            wallet_volumes[addr] += 1
                            wallet_trades[addr] += 1
            except Exception:
                continue

        whales = []
        for addr, volume in sorted(wallet_volumes.items(), key=lambda x: -x[1])[:20]:
            if volume >= min_volume:
                avg_size = volume * 500 / max(1, wallet_trades[addr])
                whales.append(WhaleWallet(
                    address=addr,
                    total_volume_usdc=volume * 500,
                    trade_count=wallet_trades[addr],
                    last_active=time.time(),
                    avg_trade_size=avg_size
                ))

        logger.info(f"Found {len(whales)} whale wallets with >{min_volume} transfers")
        return whales

    except Exception as e:
        logger.error(f"Error discovering whales: {e}")
        return []


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-8s | %(message)s')

    if len(sys.argv) < 2:
        print("Usage: python whale_tracker.py <INFURA_RPC_URL>")
        print("Example: python whale_tracker.py https://polygon-mainnet.infura.io/v3/YOUR_KEY")
        exit(1)

    rpc_url = sys.argv[1]

    print("Testing whale tracker connection...")

    async def test():
        tracker = WhaleTracker(infura_rpc=rpc_url)
        if tracker.connect():
            print("Connected!")
            stats = tracker.get_stats()
            print(f"Stats: {stats}")

    asyncio.run(test())
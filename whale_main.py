"""
Whale Monitor for Railway Deployment

Combines:
1. Price spike detection (>1% moves = whale signals)
2. Volume spike detection (>3x average)
3. Polymarket CLOB price monitoring

Information advantage through detecting whale activity via price/volume.
"""

import asyncio
import logging
import os
import signal
import time
import json

import requests

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("whale_main")

INFURA_POLYGON_RPC = os.getenv(
    "INFURA_POLYGON_RPC",
    "https://polygon-mainnet.infura.io/v3/823a7aa01b464a208f37a8e3001ade1e"
)

from py_clob_client.client import ClobClient
from execution.order_manager import OrderManager
from core.config import WALLET_ADDRESS, PRIVATE_KEY, PAPER_TRADE
from whale_tracker import WhaleVolumeDetector, WhaleSignal, WhaleTracker, PolygonscanWhaleDiscovery


async def get_whale_tokens(limit: int = 20) -> list:
    """Fetch tokens with highest trading activity from Polymarket."""
    try:
        resp = requests.get(
            "https://clob.polymarket.com/markets",
            params={"limit": 100, "closed": False},
            timeout=10
        )
        data = resp.json()
        markets = data.get('data', [])

        whale_tokens = []
        for m in markets[:limit]:
            tokens = m.get('tokens', [])
            if tokens:
                token = tokens[0]
                if isinstance(token, dict):
                    token_id = token.get('token_id')
                    if token_id:
                        whale_tokens.append({
                            'token_id': token_id,
                            'question': m.get('question', '')[:50],
                            'condition_id': m.get('condition_id'),
                            'volume_24h': m.get('volume24hr', 0) or 0
                        })

        logger.info(f"Fetched {len(whale_tokens)} whale-active tokens from Polymarket")
        return whale_tokens

    except Exception as e:
        logger.error(f"Failed to fetch whale tokens: {e}")
        return []


async def get_token_volume(token_id: str) -> float:
    """Fetch 24h volume for a token from Polymarket API."""
    try:
        resp = requests.get(
            f"https://clob.polymarket.com/markets/{token_id}",
            timeout=10
        )
        if resp.status_code == 200:
            data = resp.json()
            return float(data.get('volume24hr', 0) or 0)
    except Exception:
        pass
    return 0


async def main():
    global running
    running = True

    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())

    position_size = float(os.getenv("WHALE_POSITION_SIZE", "0.02"))
    price_spike_threshold = float(os.getenv("PRICE_SPIKE_THRESHOLD", "0.3"))
    volume_spike_threshold = float(os.getenv("VOLUME_SPIKE_THRESHOLD", "3.0"))

    logger.info("=" * 60)
    logger.info("WHALE WALLET MONITOR - Railway Deployment")
    logger.info("=" * 60)
    logger.info(f"Position Size: {position_size*100:.0f}% Kelly")
    logger.info(f"Price Spike Threshold: {price_spike_threshold}%")
    logger.info(f"Volume Spike Threshold: {volume_spike_threshold}x")
    logger.info(f"Paper Trading: {PAPER_TRADE}")
    logger.info(f"Infura RPC: {INFURA_POLYGON_RPC[:50]}...")

    logger.info("Initializing CLOB client...")
    client = ClobClient(
        "https://clob.polymarket.com/",
        chain_id=137,
        key=PRIVATE_KEY
    )
    client.set_api_creds(client.create_or_derive_api_creds())
    logger.info(f"Client ready. Wallet: {WALLET_ADDRESS[:10]}...")

    order_manager = OrderManager()
    logger.info(f"OrderManager ready (Paper: {PAPER_TRADE})")

    whale_tokens = await get_whale_tokens(limit=20)
    if not whale_tokens:
        logger.error("No tokens available to monitor")
        return

    logger.info(f"Monitoring {len(whale_tokens)} whale-active tokens")

    volume_detector = WhaleVolumeDetector(
        window_size=20,
        spike_threshold=volume_spike_threshold,
        min_volume=10000
    )

    tracker = WhaleTracker(
        infura_rpc=INFURA_POLYGON_RPC,
        token_ids=[t['token_id'] for t in whale_tokens],
        whale_threshold=10000,
        volume_spike_threshold=volume_spike_threshold
    )

    POLYGONSCAN_API_KEY = os.getenv("POLYGONSCAN_API_KEY", "")
    if POLYGONSCAN_API_KEY:
        logger.info("Discovering whale wallets via Polygonscan API...")
        poly_scan = PolygonscanWhaleDiscovery(POLYGONSCAN_API_KEY)
        whales = poly_scan.get_top_wallets_by_usdc_transfers(limit=20)
        for w in whales:
            tracker.add_tracked_wallet(w.address)
            logger.info(f"  🐋 {w.address[:20]}... | ${w.total_volume_usdc/1e6:.2f}M | {w.trade_count} txs")
        logger.info(f"Tracking {len(tracker.tracked_wallets)} whale wallets")
    else:
        logger.info("POLYGONSCAN_API_KEY not set - whale wallet tracking disabled")

    positions = {}
    last_prices = {}
    token_map = {t['token_id']: t for t in whale_tokens}
    price_history = {t['token_id']: [] for t in whale_tokens}
    poll_count = 0
    last_wallet_check = 0

    async def execute_trade(token_id: str, direction: str, price: float, shares: float, reason: str):
        """Execute a trade based on whale signal."""
        logger.info(f"   Action: {direction} {shares:.2f} shares (${shares * price:.0f}) [{reason}]")
        result = await order_manager.place_order(token_id, direction, price, shares)

        if result and result.get('status') == 'success':
            positions[token_id] = {
                'direction': direction,
                'entry_price': price,
                'shares': shares,
                'entry_time': time.time(),
                'reason': reason
            }
            logger.info(f"   ✅ Position opened: {direction}")
            return True
        else:
            logger.warning(f"   ❌ Trade failed: {result}")
            return False

    async def check_exit(token_id: str, price: float):
        """Check if we should exit an existing position."""
        if token_id not in positions:
            return

        pos = positions[token_id]
        entry = pos['entry_price']

        if pos['direction'] == 'BUY':
            pnl_pct = (price - entry) / entry
        else:
            pnl_pct = (entry - price) / entry

        should_exit = False
        exit_reason = ""

        if pnl_pct >= 0.10:
            should_exit = True
            exit_reason = f"TAKE PROFIT: {pnl_pct*100:+.1f}%"
        elif pnl_pct <= -0.05:
            should_exit = True
            exit_reason = f"STOP LOSS: {pnl_pct*100:+.1f}%"
        elif time.time() - pos['entry_time'] > 3600:
            should_exit = True
            exit_reason = f"TIME EXIT: {pnl_pct*100:+.1f}%"

        if should_exit:
            logger.info(f"📤 {exit_reason}")
            close_side = 'SELL' if pos['direction'] == 'BUY' else 'BUY'
            await order_manager.place_order(token_id, close_side, price, pos['shares'])
            del positions[token_id]

    logger.info("=" * 60)
    logger.info("WHALE MONITOR STARTED")
    logger.info("=" * 60)

    try:
        while running:
            try:
                for token_data in whale_tokens:
                    token_id = token_data['token_id']

                    try:
                        result = client.get_last_trade_price(token_id)
                        if result:
                            price = float(result.get('price', 0))
                            if price > 0:
                                old_price = last_prices.get(token_id)
                                last_prices[token_id] = price

                                price_history[token_id].append(price)
                                if len(price_history[token_id]) > 60:
                                    price_history[token_id] = price_history[token_id][-60:]

                                # Price spike detection
                                if old_price and old_price > 0:
                                    change_pct = abs(price - old_price) / old_price * 100

                                    if change_pct >= price_spike_threshold:
                                        direction = 'BUY' if price > old_price else 'SELL'
                                        logger.info("")
                                        logger.info(f"🐋 WHALE SIGNAL (PRICE)")
                                        logger.info(f"   Token: {token_data['question']}")
                                        logger.info(f"   Price: {old_price:.4f} → {price:.4f} ({change_pct:+.2f}%)")
                                        logger.info(f"   Direction: {direction}")
                                        logger.info(f"   History: {price_history[token_id][-10:]}")

                                        if token_id not in positions and price > 0.01:
                                            balance = 10000
                                            if order_manager.tracker:
                                                balance = order_manager.tracker.virtual_balance

                                            position_value = balance * position_size
                                            shares = position_value / price

                                            if shares > 0:
                                                await execute_trade(
                                                    token_id, direction, price, shares,
                                                    f"PRICE_SPIKE_{change_pct:.1f}%"
                                                )

                                                # Volume tracking
                                vol = token_data.get('volume_24h', 0)
                                if vol > 0:
                                    volume_detector.add_volume(token_id, vol)

                                # Volume spike detection
                                is_spike, ratio, vol = volume_detector.is_spike(token_id)
                                if is_spike:
                                    logger.info("")
                                    logger.info(f"📊 VOLUME SPIKE")
                                    logger.info(f"   Token: {token_data['question']}")
                                    logger.info(f"   Volume: {ratio:.1f}x average")
                                    logger.info(f"   Last 5 prices: {price_history[token_id][-5:]}")

                                # Check exits for existing positions
                                if token_id in positions:
                                    await check_exit(token_id, price)

                    except Exception as e:
                        pass

                poll_count += 1
                
                # Check whale wallets every 2 minutes (every 12 polls at 10s interval)
                if poll_count - last_wallet_check >= 12 and tracker.tracked_wallets:
                    wallet_signals = await tracker.check_whale_wallets()
                    for sig in wallet_signals:
                        logger.info("")
                        logger.info(f"🐋 WHALE WALLET SIGNAL")
                        logger.info(f"   Wallet: {sig.wallet_address[:20]}...")
                        logger.info(f"   Reason: {sig.reason}")
                    last_wallet_check = poll_count

                if poll_count % 6 == 0:
                    open_pos = len(positions)
                    balance = order_manager.tracker.virtual_balance if order_manager.tracker else 0
                    logger.info(f"Status: Balance=${balance:.2f} | Open={open_pos} | Prices checked={poll_count}")

                await asyncio.sleep(10)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                await asyncio.sleep(10)

    finally:
        logger.info("")
        logger.info("=" * 60)
        logger.info("SHUTDOWN REPORT")
        logger.info("=" * 60)
        if order_manager.tracker:
            logger.info(f"Final balance: ${order_manager.tracker.virtual_balance:.2f}")
        logger.info(f"Open positions: {len(positions)}")
        logger.info("Whale Monitor stopped")


def signal_handler():
    global running
    logger.info("Shutdown signal received")
    running = False


if __name__ == "__main__":
    asyncio.run(main())
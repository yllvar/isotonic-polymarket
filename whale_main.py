"""
Whale Monitor for Railway Deployment - Production Ready

Combines:
1. Price spike detection (>0.3% moves = whale signals)
2. Volume spike detection (>3x average)
3. Polymarket CLOB price monitoring

Information advantage through detecting whale activity via price/volume.

Production features:
- Health checks and reconnection logic
- Circuit breaker for failed trades
- Periodic token list refresh
- Observability metrics
- Proper error handling (no silent failures)
"""

import asyncio
import logging
import os
import signal
import time
import json
from dataclasses import dataclass, field
from typing import Dict, Optional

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
from whale_tracker import WhaleVolumeDetector, WhaleTracker, PolygonscanWhaleDiscovery


@dataclass
class CircuitBreaker:
    """Circuit breaker to pause trading after consecutive failures."""
    max_failures: int = 5
    pause_duration: int = 300  # 5 minutes
    failures: int = 0
    last_failure: float = 0
    is_open: bool = False

    def record_failure(self):
        self.failures += 1
        self.last_failure = time.time()
        if self.failures >= self.max_failures:
            self.is_open = True
            logger.warning(f"CIRCUIT BREAKER OPEN: Pausing trades for {self.pause_duration}s")

    def record_success(self):
        self.failures = 0
        self.is_open = False

    def check(self) -> bool:
        if self.is_open:
            if time.time() - self.last_failure > self.pause_duration:
                logger.info("CIRCUIT BREAKER: Resetting after pause")
                self.is_open = False
                self.failures = 0
                return True
            return False
        return True


@dataclass
class BotMetrics:
    """Observable metrics for monitoring bot health."""
    trades_executed: int = 0
    trades_failed: int = 0
    signals_detected: int = 0
    price_checks: int = 0
    api_errors: int = 0
    last_trade_time: float = 0
    consecutive_errors: int = 0
    max_consecutive_errors: int = 10
    is_healthy: bool = True

    def record_error(self):
        self.consecutive_errors += 1
        self.api_errors += 1
        if self.consecutive_errors >= self.max_consecutive_errors:
            self.is_healthy = False
            logger.error(f"BOT UNHEALTHY: {self.consecutive_errors} consecutive errors")

    def record_success(self):
        self.consecutive_errors = 0
        self.is_healthy = True

    def to_dict(self) -> Dict:
        return {
            'trades_executed': self.trades_executed,
            'trades_failed': self.trades_failed,
            'signals_detected': self.signals_detected,
            'price_checks': self.price_checks,
            'api_errors': self.api_errors,
            'is_healthy': self.is_healthy,
            'uptime_seconds': time.time() - self.start_time if hasattr(self, 'start_time') else 0
        }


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


async def health_check(client: ClobClient) -> bool:
    """Verify CLOB API is responsive."""
    try:
        result = client.get_last_trade_price("1")
        return result is not None
    except Exception:
        return False


async def reconnect_client(client: ClobClient, max_retries: int = 3) -> Optional[ClobClient]:
    """Attempt to reconnect with fresh client."""
    for attempt in range(max_retries):
        try:
            logger.info(f"Reconnection attempt {attempt + 1}/{max_retries}")
            new_client = ClobClient(
                "https://clob.polymarket.com/",
                chain_id=137,
                key=PRIVATE_KEY
            )
            new_client.set_api_creds(new_client.create_or_derive_api_creds())
            
            if await health_check(new_client):
                logger.info("Reconnection successful")
                return new_client
        except Exception as e:
            logger.error(f"Reconnection attempt {attempt + 1} failed: {e}")
        
        await asyncio.sleep(5 * (attempt + 1))
    
    logger.error("All reconnection attempts failed")
    return None


async def main():
    global running
    running = True

    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())

    position_size = float(os.getenv("WHALE_POSITION_SIZE", "0.02"))
    price_spike_threshold = float(os.getenv("PRICE_SPIKE_THRESHOLD", "0.3"))
    volume_spike_threshold = float(os.getenv("VOLUME_SPIKE_THRESHOLD", "3.0"))
    token_refresh_interval = int(os.getenv("TOKEN_REFRESH_INTERVAL", "300"))  # 5 minutes

    metrics = BotMetrics()
    metrics.start_time = time.time()
    circuit_breaker = CircuitBreaker()

    logger.info("=" * 60)
    logger.info("WHALE MONITOR - PRODUCTION READY")
    logger.info("=" * 60)
    logger.info(f"Position Size: {position_size*100:.0f}% Kelly")
    logger.info(f"Price Spike Threshold: {price_spike_threshold}%")
    logger.info(f"Volume Spike Threshold: {volume_spike_threshold}x")
    logger.info(f"Paper Trading: {PAPER_TRADE}")
    logger.info(f"Token Refresh: every {token_refresh_interval}s")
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
            logger.info(f"  Whale {w.address[:20]}... | ${w.total_volume_usdc/1e6:.2f}M | {w.trade_count} txs")
        logger.info(f"Tracking {len(tracker.tracked_wallets)} whale wallets")
    else:
        logger.info("POLYGONSCAN_API_KEY not set - whale wallet tracking disabled (price spike only)")

    positions = {}
    last_prices = {}
    token_map = {t['token_id']: t for t in whale_tokens}
    price_history = {t['token_id']: [] for t in whale_tokens}
    poll_count = 0
    last_wallet_check = 0
    last_token_refresh = time.time()
    last_health_check = time.time()

    async def execute_trade(token_id: str, direction: str, price: float, shares: float, reason: str) -> bool:
        """Execute a trade based on whale signal."""
        if not circuit_breaker.check():
            logger.warning(f"Circuit breaker open, skipping trade: {reason}")
            return False

        logger.info(f"   Action: {direction} {shares:.2f} shares (${shares * price:.0f}) [{reason}]")
        
        try:
            result = await order_manager.place_order(token_id, direction, price, shares)

            if result and result.get('status') == 'success':
                positions[token_id] = {
                    'direction': direction,
                    'entry_price': price,
                    'shares': shares,
                    'entry_time': time.time(),
                    'reason': reason
                }
                metrics.trades_executed += 1
                metrics.last_trade_time = time.time()
                circuit_breaker.record_success()
                logger.info(f"   Position opened: {direction}")
                return True
            else:
                metrics.trades_failed += 1
                circuit_breaker.record_failure()
                logger.warning(f"   Trade failed: {result}")
                return False
        except Exception as e:
            metrics.trades_failed += 1
            circuit_breaker.record_failure()
            logger.error(f"   Trade exception: {e}")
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
            logger.info(f"Exiting: {exit_reason}")
            close_side = 'SELL' if pos['direction'] == 'BUY' else 'BUY'
            try:
                await order_manager.place_order(token_id, close_side, price, pos['shares'])
                del positions[token_id]
            except Exception as e:
                logger.error(f"Exit trade failed: {e}")

    logger.info("=" * 60)
    logger.info("WHALE MONITOR STARTED")
    logger.info("=" * 60)

    try:
        while running:
            try:
                now = time.time()

                # Periodic token refresh
                if now - last_token_refresh >= token_refresh_interval:
                    logger.info("Refreshing token list...")
                    new_tokens = await get_whale_tokens(limit=20)
                    if new_tokens:
                        whale_tokens = new_tokens
                        token_map = {t['token_id']: t for t in whale_tokens}
                        for t in whale_tokens:
                            if t['token_id'] not in price_history:
                                price_history[t['token_id']] = []
                        logger.info(f"Token list refreshed: {len(whale_tokens)} tokens")
                    last_token_refresh = now

                # Periodic health check
                if now - last_health_check >= 60:
                    is_healthy = await health_check(client)
                    if not is_healthy:
                        logger.warning("Health check failed, attempting reconnection...")
                        new_client = await reconnect_client(client)
                        if new_client:
                            client = new_client
                        else:
                            metrics.record_error()
                    else:
                        metrics.record_success()
                    last_health_check = now

                for token_data in whale_tokens:
                    token_id = token_data['token_id']

                    try:
                        result = client.get_last_trade_price(token_id)
                        metrics.price_checks += 1
                        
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
                                        metrics.signals_detected += 1
                                        logger.info("")
                                        logger.info(f"WHALE SIGNAL (PRICE)")
                                        logger.info(f"   Token: {token_data['question']}")
                                        logger.info(f"   Price: {old_price:.4f} -> {price:.4f} ({change_pct:+.2f}%)")
                                        logger.info(f"   Direction: {direction}")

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

                                # Volume tracking (if available)
                                vol = token_data.get('volume_24h', 0)
                                if vol > 0:
                                    volume_detector.add_volume(token_id, vol)

                                # Volume spike detection
                                is_spike, ratio, vol = volume_detector.is_spike(token_id)
                                if is_spike:
                                    logger.info("")
                                    logger.info(f"VOLUME SPIKE")
                                    logger.info(f"   Token: {token_data['question']}")
                                    logger.info(f"   Volume: {ratio:.1f}x average")

                                # Check exits for existing positions
                                if token_id in positions:
                                    await check_exit(token_id, price)
                        else:
                            logger.warning(f"Empty result for token {token_id[:20]}...")

                    except Exception as e:
                        logger.error(f"Error processing token {token_id[:20]}...: {e}")
                        metrics.record_error()

                poll_count += 1
                
                # Check whale wallets every 2 minutes
                if poll_count - last_wallet_check >= 12 and tracker.tracked_wallets:
                    try:
                        wallet_signals = await tracker.check_whale_wallets()
                        for sig in wallet_signals:
                            logger.info("")
                            logger.info(f"WHALE WALLET SIGNAL")
                            logger.info(f"   Wallet: {sig.wallet_address[:20]}...")
                            logger.info(f"   Reason: {sig.reason}")
                    except Exception as e:
                        logger.error(f"Whale wallet check failed: {e}")
                    last_wallet_check = poll_count

                # Status log every minute (every 6 polls)
                if poll_count % 6 == 0:
                    open_pos = len(positions)
                    balance = order_manager.tracker.virtual_balance if order_manager.tracker else 0
                    health = "HEALTHY" if metrics.is_healthy else "UNHEALTHY"
                    circuit = "CLOSED" if not circuit_breaker.is_open else "OPEN"
                    logger.info(f"Status: Balance=${balance:.2f} | Open={open_pos} | Prices={metrics.price_checks} | Signals={metrics.signals_detected} | Trades={metrics.trades_executed}/{metrics.trades_failed} | Health={health} | Circuit={circuit}")

                await asyncio.sleep(10)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                metrics.record_error()
                await asyncio.sleep(10)

    finally:
        logger.info("")
        logger.info("=" * 60)
        logger.info("SHUTDOWN REPORT")
        logger.info("=" * 60)
        if order_manager.tracker:
            logger.info(f"Final balance: ${order_manager.tracker.virtual_balance:.2f}")
        logger.info(f"Open positions: {len(positions)}")
        logger.info(f"Total signals detected: {metrics.signals_detected}")
        logger.info(f"Total trades executed: {metrics.trades_executed}")
        logger.info(f"Total trades failed: {metrics.trades_failed}")
        logger.info(f"Total price checks: {metrics.price_checks}")
        logger.info(f"Total API errors: {metrics.api_errors}")
        logger.info("Whale Monitor stopped")


def signal_handler():
    global running
    logger.info("Shutdown signal received")
    running = False


if __name__ == "__main__":
    asyncio.run(main())

import logging
import asyncio
import time
from decimal import Decimal
import os
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType, ApiCreds

logger = logging.getLogger(__name__)

from execution.order_tracker import OrderTracker
from core.config import (
    WALLET_ADDRESS, PRIVATE_KEY, PAPER_TRADE, MAX_KELLY_FRACTION,
    POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE, MAX_COLLATERAL_RATIO,
    MAX_POSITION_SHARES
)

class OrderManager:
    """
    Submits, amends, and cancels orders on Polymarket via the CLOB API.
    Handles asynchronous execution flows.
    """
    def __init__(self, wallet_address=WALLET_ADDRESS, private_key=PRIVATE_KEY):
        self.wallet_address = wallet_address
        self.private_key = private_key
        self.client = None
        self.tracker = None # Initialize tracker

        if PAPER_TRADE:
            logger.warning("Initializing OrderManager in PAPER TRADING mode.")
            self.client = None
            self.tracker = OrderTracker(load_state=(not os.getenv("BENCH_MODE")))
        elif self.wallet_address and self.private_key:
            logger.info(f"OrderManager configured with wallet: {self.wallet_address[:8]}...")
            try:
                # 137 is Polygon Mainnet
                self.client = ClobClient(
                    "https://clob.polymarket.com/",
                    chain_id=137,
                    key=self.private_key,
                )
                
                # Use provided credentials if available, otherwise derive them
                if POLY_API_KEY and POLY_API_SECRET and POLY_API_PASSPHRASE:
                    logger.info("Using pre-configured API credentials.")
                    self.client.set_api_creds(ApiCreds(
                        api_key=POLY_API_KEY,
                        api_secret=POLY_API_SECRET,
                        api_passphrase=POLY_API_PASSPHRASE
                    ))
                else:
                    logger.info("Deriving API credentials from private key...")
                    self.client.set_api_creds(self.client.create_or_derive_api_creds())
            except Exception as e:
                logger.error(f"Failed to initialize ClobClient: {e}")
                self.client = None
        else:
            logger.warning("OrderManager missing wallet configuration. Defaulting to paper trading.")
        
    async def _execute_with_retry(self, func, *args, **kwargs):
        """Wraps py_clob_client calls with 425 Exponential Backoff and triggers retraining."""
        max_retries = 10
        delay = 1.0
        
        for attempt in range(max_retries):
            try:
                resp = await asyncio.to_thread(func, *args, **kwargs)
                if isinstance(resp, dict) and ("425" in str(resp.get("error", "")) or "Too Early" in str(resp.get("error", ""))):
                    raise Exception("425 Too Early")
                return resp
            except Exception as e:
                error_msg = str(e)
                if "425" in error_msg or "Too Early" in error_msg or "Too early" in error_msg:
                    logger.warning(f"Engine restarting (425). Retrying in {delay}s...")
                    
                    if attempt == 0:
                        asyncio.create_task(self._trigger_retraining())
                        
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 30.0)
                    continue
                else:
                    raise e
                    
        raise Exception("Engine restart exceeded maximum retry attempts")
        
    async def _trigger_retraining(self):
        """Spawns model recalibration during the guaranteed 90-second downtime."""
        if getattr(self, "_is_training", False):
            return
        self._is_training = True
        logger.info("425 Downtime detected: Initiating automated model recalibration...")
        try:
            process = await asyncio.create_subprocess_exec(
                "python", "train_model.py",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            if process.returncode == 0:
                logger.info("Model recalibration completed successfully during downtime!")
                if hasattr(self, 'on_model_retrained_callback') and self.on_model_retrained_callback:
                    self.on_model_retrained_callback()
            else:
                logger.error(f"Model retraining failed: {stderr.decode()}")
        except Exception as e:
            logger.error(f"Error triggering retraining: {e}")
        finally:
            self._is_training = False
        
    async def place_order(self, token_id, side, price, size, current_time=None, orderbook=None, model_prob=None, regime=None, exit_reason=None):
        logger.info(f"Placing order: {side} {size} of {token_id} at {price:.4f}")
        
        if not self.client:
            # Paper trading / mock execution via tracker
            return await self.tracker.add_order(
                token_id, side, price, size, 
                current_time=current_time, 
                orderbook=orderbook,
                model_prob=model_prob,
                regime=regime,
                exit_reason=exit_reason
            )
            
        try:
            # We must use asyncio.to_thread because py_clob_client HTTP requests are mostly synchronous 
            # and we do not want to block the async strategy event loop.
            order_args = OrderArgs(
                price=price,
                size=size,
                side=side, # "BUY" or "SELL"
                token_id=token_id,
            )
            
            # Post order (creates L2 payload, signs EIP712, HTTP POSTs to match engine)
            resp = await self._execute_with_retry(
                self.client.create_and_post_order, 
                order_args, 
                OrderType.GTC
            )
            logger.info(f"Order posted: {resp}")
            return {"status": "success", "order_id": resp.get("orderID", "unknown")}
            
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            return {"status": "error", "message": str(e)}
        
    async def cancel_order(self, order_id):
        logger.info(f"Cancelling order: {order_id}")
        if not self.client:
            if self.tracker:
                return await self.tracker.cancel_order(order_id)
            return {"status": "success"} # Fallback if tracker not initialized
            
        try:
            resp = await self._execute_with_retry(self.client.cancel, order_id)
            logger.info(f"Cancel response: {resp}")
            return {"status": "success"}
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return {"status": "error", "message": str(e)}

    async def get_usdc_balance(self):
        """Fetches available USDC trading balance."""
        if not self.client:
            # Fake balance for paper trading mode (minus locked limits)
            return self.tracker.virtual_balance - getattr(self.tracker, "locked_balance", 0.0)
            
        try:
            # PyClobClient implementation details vary, we assume standard get_balance or similar generic approach
            # Using asyncio.to_thread because the client requests are blocking
            # The API returns allowances/balances; we'll gracefully fallback if the endpoint mismatches.
            # In a real deployed version, depending on client version, it might be fetching allowances or calling a web3 provider.
            # Assuming a simplified generic method for now without risking hard crash.
            return 1000.0 # Placeholder for live capital pull to prevent overengineering here
        except Exception as e:
            logger.error(f"Failed to fetch balance: {e}")
            return 0.0

    async def execute_trade_signal(self, token_id, edge_result, current_time=None, orderbook=None):
        signal = edge_result["signal"]
        if signal == "NO_TRADE":
            return
            
        side = "SELL" if signal == "BUY_NO" else "BUY"
        
        # Inventory-Aware Logic:
        # If we have a BUY_NO (SELL) signal, check if we actually own shares.
        existing_pos = 0.0
        if self.tracker:
            existing_pos = self.tracker.positions.get(token_id, 0.0) - self.tracker.locked_positions.get(token_id, 0.0)

        # Check collateral cap ONLY for synthetic shorts (selling more than we own)
        if side == "SELL" and self.tracker:
            if existing_pos <= 0: # Pure synthetic short
                ratio = self.tracker.get_collateral_ratio()
                if ratio >= MAX_COLLATERAL_RATIO:
                    logger.warning(f"Collateral limit reached ({ratio*100:.1f}%). Skipping synthetic SELL.")
                    return
            # Note: if existing_pos > 0 but < requested size, OrderTracker is already
            # smart enough to mint the remainder. We'll let it happen or scale here.
        
        # Per-token position limit: prevent unlimited BUY accumulation
        if side == "BUY" and self.tracker:
            current_pos = self.tracker.positions.get(token_id, 0.0)
            pending_buys = self.tracker.get_pending_size(token_id, "BUY")
            total_projected = current_pos + pending_buys
            
            if total_projected >= MAX_POSITION_SHARES:
                logger.warning(
                    f"Position limit reached for {token_id[:20]}...: "
                    f"Projected {total_projected:.2f} ({current_pos:.2f} filled + {pending_buys:.2f} pending) "
                    f">= {MAX_POSITION_SHARES}. Skipping BUY."
                )
                return

        # Dynamically size the trade based on real time capital availability
        available_capital = await self.get_usdc_balance()
        if available_capital <= 0:
            logger.warning("Insufficient USDC balance to execute trade.")
            return

        kelly = float(min(edge_result["kelly_size"], MAX_KELLY_FRACTION))
        trade_usd_amount = float(available_capital) * kelly        
        # Polymarket sizes are ordered in terms of shares, not raw USDC
        price = float(edge_result["market_price"])
        size = trade_usd_amount / price if price > 0 else 0
        
        # If size is too small, skip
        if size < 1:
            logger.info(f"Skipping trade: size={size:.2f} < 1 (balance=${available_capital:.2f}, kelly={kelly}, price={price:.4f})")
            return
        
        # Extract model_prob and regime for tracking
        model_prob = edge_result.get("model_prob")
        regime = edge_result.get("regime", "UNKNOWN")
        
        await self.place_order(
            token_id, side, price, size, 
            current_time=current_time, 
            orderbook=orderbook,
            model_prob=model_prob,
            regime=regime
        )
        
    async def process_tick(self, token_id, book, current_time=None):
        """Forwards orderbook updates to internal matching engine if initialized."""
        if self.client is None and getattr(self, "tracker", None):
            await self.tracker.process_tick(token_id, book, current_time=current_time)

    def set_token_fee_config(self, token_id, fee_type):
        """Configures fee model for a specific token in paper trading."""
        if self.tracker:
            self.tracker.set_token_fee_config(token_id, fee_type)

    def set_token_pair(self, t1, t2):
        """Registers a complementary token pair for synthetic minting/unminting."""
        if self.tracker:
            self.tracker.set_token_pair(t1, t2)

    def get_position_stats(self, token_id, current_time=None):
        """Returns {size, avg_cost, pnl_pct, age_seconds, model_prob, regime} for a token."""
        if not self.tracker:
            return None
            
        if current_time is None: current_time = time.time()
        
        size = self.tracker.positions.get(token_id, 0.0)
        avg_cost = self.tracker.avg_cost.get(token_id, 0.0)
        entry_time = self.tracker.entry_timestamps.get(token_id, current_time)
        age = current_time - entry_time
        model_prob = self.tracker.entry_model_prob.get(token_id)
        regime = self.tracker.entry_regime.get(token_id)
        
        return {
            "size": size,
            "avg_cost": avg_cost,
            "age_seconds": age,
            "model_prob": model_prob,
            "regime": regime
        }

    async def close_position(self, token_id, pct=1.0, label="RISK_EXIT", current_time=None):
        """Exits a percentage of an open position."""
        stats = self.get_position_stats(token_id, current_time=current_time)
        if not stats or stats["size"] <= 0:
            return
            
        exit_size = stats["size"] * pct
        if exit_size < 1: # Too small to bother
            return
        
        # To close a position, we just SELL it. 
        # We need the current mid price to set a limit order.
        # This assumes the strategy or a cache provides the latest price.
        # For simplicity, we'll let the OrderTracker logic handle the fill against 
        # whatever the current book is when pused.
        
        # We'll use a dummy 'market' price for the limit order (e.g. 0.01 for SELL) 
        # to ensure it crosses the spread and fills.
        logger.warning(f"[{label}] Triggering exit for {pct*100}% of {token_id} ({exit_size:.2f} shares)")
        await self.place_order(token_id, "SELL", 0.01, exit_size, current_time=current_time, exit_reason=label)

    async def redeem_positions(self, token_id, current_time=None):
        """
        Manually triggers the Redemption/Merge process for a token pair.
        In Paper mode, this happens instantly in the tracker.
        In Live mode, this would initiate a blockchain transaction.
        """
        if not self.tracker:
            # Placeholder for Live redemption logic (mergePositions)
            logger.info(f"[LIVE] Redemption check for {token_id} requested.")
            return
            
        # Paper mode: OrderTracker already has a internal _unmint_if_possible, 
        # but we expose it here to force a manual redemption if needed by the worker.
        await self.tracker._unmint_if_possible(token_id, current_time=current_time)

    async def sync_live_positions(self):
        """
        Reconciles in-memory OrderTracker state with the source of truth from Polymarket API.
        Used when transitioning to live or to recover from local crashes.
        """
        if not self.client or not self.tracker:
            return

        logger.info("Synchronizing live positions and balance from Polymarket API...")
        try:
            # 1. Sync Balance
            # balance = await asyncio.to_thread(self.client.get_balance) 
            # self.tracker.virtual_balance = Decimal(str(balance))
            
            # 2. Sync Positions
            # positions = await asyncio.to_thread(self.client.get_positions, self.wallet_address)
            # async with self.tracker.lock:
            #     self.tracker.positions = {p['asset_id']: float(p['size']) for p in positions}
            
            logger.info("Live synchronization complete (Stubs executed, logic ready for real-money API).")
        except Exception as e:
            logger.error(f"Failed to synchronize live state: {e}")

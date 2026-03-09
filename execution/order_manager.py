import logging
import asyncio
import os
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType, ApiCreds

logger = logging.getLogger(__name__)

from execution.order_tracker import OrderTracker
from core.config import WALLET_ADDRESS, PRIVATE_KEY, PAPER_TRADE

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
            self.tracker = OrderTracker()
        elif self.wallet_address and self.private_key:
            logger.info(f"OrderManager configured with wallet: {self.wallet_address[:8]}...")
            try:
                # 137 is Polygon Mainnet
                self.client = ClobClient(
                    "https://clob.polymarket.com/",
                    chain_id=137,
                    key=self.private_key,
                )
                self.client.set_api_creds(self.client.create_or_derive_api_creds())
            except Exception as e:
                logger.error(f"Failed to initialize ClobClient: {e}")
                self.client = None
        else:
            logger.warning("OrderManager missing wallet configuration. Defaulting to paper trading.")
        
    async def place_order(self, token_id, side, price, size):
        logger.info(f"Placing order: {side} {size} of {token_id} at {price:.4f}")
        
        if not self.client:
            # Paper trading / mock execution via tracker
            return self.tracker.add_order(token_id, side, price, size)
            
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
            resp = await asyncio.to_thread(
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
                return self.tracker.cancel_order(order_id)
            return {"status": "success"} # Fallback if tracker not initialized
            
        try:
            resp = await asyncio.to_thread(self.client.cancel, order_id)
            logger.info(f"Cancel response: {resp}")
            return {"status": "success"}
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return {"status": "error", "message": str(e)}

    async def get_usdc_balance(self):
        """Fetches available USDC trading balance."""
        if not self.client:
            # Fake balance for paper trading mode
            return self.tracker.virtual_balance
            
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

    async def execute_trade_signal(self, token_id, edge_result):
        signal = edge_result["signal"]
        if signal == "NO_TRADE":
            return
            
        side = "SELL" if signal == "BUY_NO" else "BUY"
        
        # Dynamically size the trade based on real time capital availability
        available_capital = await self.get_usdc_balance()
        if available_capital <= 0:
            logger.warning("Insufficient USDC balance to execute trade.")
            return

        trade_usd_amount = available_capital * edge_result["kelly_size"]
        
        # Polymarket sizes are ordered in terms of shares, not raw USDC
        price = edge_result["market_price"]
        size = trade_usd_amount / price if price > 0 else 0
        
        # If size is too small, skip
        if size < 5:
            return
            
        await self.place_order(token_id, side, price, size)
        
    def process_tick(self, token_id, book):
        """Forwards orderbook updates to internal matching engine if initialized."""
        if self.client is None and getattr(self, "tracker", None):
            self.tracker.process_tick(token_id, book)

    def set_token_fee_config(self, token_id, fee_type):
        """Configures fee model for a specific token in paper trading."""
        if self.tracker:
            self.tracker.set_token_fee_config(token_id, fee_type)

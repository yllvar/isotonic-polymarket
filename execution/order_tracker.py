import uuid
import logging
import time

from data.trade_logger import TradeLogger

logger = logging.getLogger(__name__)

class OrderTracker:
    """
    In-memory matching engine for walk-forward backtesting.
    Simulates limit order executions against live WebSocket L2 streams.
    """
    def __init__(self):
        self.pending_orders = {}
        self.filled_orders = []
        self.canceled_orders = []
        self.virtual_balance = 1000.0
        self.virtual_pnl = 0.0
        self.trade_logger = TradeLogger()
        self.token_fees = {} # token_id -> {"rate": float, "exp": int}
        
    def set_token_fee_config(self, token_id, fee_type="crypto"):
        """Sets fee parameters based on market category."""
        if fee_type.lower() == "crypto":
            self.token_fees[token_id] = {"rate": 0.25, "exp": 2}
        elif fee_type.lower() == "sports":
            self.token_fees[token_id] = {"rate": 0.0175, "exp": 1}
        else:
            self.token_fees[token_id] = {"rate": 0.0, "exp": 0} # No fees

    def add_order(self, token_id, side, price, size):
        order_id = f"virtual_{uuid.uuid4().hex[:8]}"
        order = {
            "id": order_id,
            "token_id": token_id,
            "side": side.upper(),
            "price": float(price),
            "size": float(size),
            "timestamp": time.time(),
            "status": "PENDING"
        }
        self.pending_orders[order_id] = order
        logger.info(f"[PAPER] Order placed: {side} {size:.2f} shares of {token_id} @ ${price:.3f}")
        return {"status": "success", "order_id": order_id}

    def cancel_order(self, order_id):
        if order_id in self.pending_orders:
            order = self.pending_orders.pop(order_id)
            order["status"] = "CANCELED"
            self.canceled_orders.append(order)
            logger.info(f"[PAPER] Order canceled: {order_id}")
            return {"status": "success"}
        return {"status": "error", "message": "Order not found"}

    def calculate_fee(self, token_id, size, price):
        """
        Implementation of the Polymarket fee formula:
        fee = C * p * feeRate * (p * (1 - p))^exponent
        """
        config = self.token_fees.get(token_id, {"rate": 0.25, "exp": 2}) # Default to crypto
        rate = config["rate"]
        exponent = config["exp"]
        
        if rate == 0:
            return 0.0
        
        prob_factor = price * (1.0 - price)
        if prob_factor < 0: prob_factor = 0
        
        fee = size * price * rate * (prob_factor ** exponent)
        return max(0.0001, round(fee, 4)) if fee > 0 else 0.0

    def process_tick(self, token_id, book):
        """
        Evaluates pending orders against the live L2 order book depth.
        Simulates slippage by filling across multiple levels if necessary.
        """
        if not self.pending_orders:
            return

        filled_this_tick = []

        for o_id, order in list(self.pending_orders.items()):
            if order["token_id"] != token_id:
                continue
            
            remaining_size = order["size"]
            total_filled_cost = 0.0
            levels_walked = 0
            
            can_fill = False
            target_book = book.asks if order["side"] == "BUY" else book.bids
            
            # Sort prices so we take best first
            sorted_prices = sorted(target_book.keys())
            if order["side"] == "SELL":
                sorted_prices.reverse() # SELL fills against highest bids first
                
            for p in sorted_prices:
                # Limit order price check
                if order["side"] == "BUY" and p > order["price"]:
                    break
                if order["side"] == "SELL" and p < order["price"]:
                    break
                    
                # Level liquidity
                available_at_p = float(target_book[p])
                fill_at_level = min(remaining_size, available_at_p)
                
                total_filled_cost += fill_at_level * p
                remaining_size -= fill_at_level
                levels_walked += 1
                
                if remaining_size <= 0:
                    can_fill = True
                    break
                    
            if levels_walked > 0:
                # Partial fills are now allowed.
                actual_size = order["size"] - remaining_size
                fill_price = total_filled_cost / actual_size
                
                # Update order tracking for partial fill
                order["size"] = remaining_size # Update for next tick
                
                # Calculate Fees
                fee_usdc = self.calculate_fee(token_id, actual_size, fill_price)
                
                # Record fill record 
                fill_record = {
                    "id": o_id,
                    "token_id": token_id,
                    "side": order["side"],
                    "fill_price": fill_price,
                    "actual_size": actual_size,
                    "fee_usdc": fee_usdc,
                    "fill_time": time.time()
                }
                self.filled_orders.append(fill_record)
                
                if remaining_size <= 0.001: # Fully filled
                    filled_this_tick.append(o_id)
                    del self.pending_orders[o_id]
                    order["status"] = "FILLED"
                else:
                    order["status"] = "PARTIAL"
                
                # Update virtual USDC balance
                if order["side"] == "BUY":
                    self.virtual_balance -= (actual_size * fill_price)
                else:
                    proceeds = (actual_size * fill_price) - fee_usdc
                    self.virtual_balance += proceeds
                
                self.trade_logger.log_trade(fill_record, self.virtual_balance)
                logger.info(f"[PAPER] {order['status']}: {actual_size:.2f} of {token_id} @ ${fill_price:.4f}. Fee: ${fee_usdc:.4f} USDC. V-Balance: ${self.virtual_balance:.2f}")

        return filled_this_tick

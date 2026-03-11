import uuid
import logging
import time
import os

from data.trade_logger import TradeLogger

logger = logging.getLogger(__name__)

class OrderTracker:
    """
    In-memory matching engine for walk-forward backtesting.
    Simulates limit order executions against live WebSocket L2 streams.
    """
    def __init__(self, trade_log_path="logs/paper_trades.csv"):
        self.pending_orders = {}
        self.filled_orders = []
        self.canceled_orders = []
        self.virtual_balance = 100.0
        self.locked_balance = 0.0
        self.positions = {}
        self.locked_positions = {}
        self.virtual_pnl = 0.0
        self.trade_logger = TradeLogger(filename=trade_log_path)
        self.token_fees = {} # token_id -> {"rate": float, "exp": int}
        self.token_pairs = {} # token_id -> matching_token_id (YES <-> NO)
        self.avg_cost = {} # token_id -> float (weighted average entry)
        self.entry_timestamps = {} # token_id -> float
        
        # Resume state from CSV if it exists
        self._load_state(trade_log_path)

    def _load_state(self, path):
        """Loads balance and inventory from the last known state in CSV."""
        if not os.path.exists(path):
            return
            
        try:
            import pandas as pd
            df = pd.read_csv(path)
            if df.empty:
                return
                
            # Latest balance
            self.virtual_balance = float(df['VirtualBalance'].iloc[-1])
            
            # Reconstruct Inventory
            for _, row in df.iterrows():
                token = str(row['TokenID'])
                size = float(row['Size'])
                side = str(row['Side']).upper()
                
                if side in ('BUY', 'MINT'):
                    self.positions[token] = self.positions.get(token, 0.0) + size
                elif side in ('SELL', 'UNMINT'):
                    self.positions[token] = self.positions.get(token, 0.0) - size
            
            # Clean up zero positions
            self.positions = {k: v for k, v in self.positions.items() if abs(v) > 0.001}
            logger.info(f"[TRACKER] Resumed state: ${self.virtual_balance:.2f} USDC, {len(self.positions)} active positions.")
        except Exception as e:
            logger.error(f"Failed to resume OrderTracker state: {e}")


    def set_token_pair(self, t1, t2):
        """Registers a complementary token pair for synthetic minting/unminting."""
        self.token_pairs[t1] = t2
        self.token_pairs[t2] = t1

    def _unmint_if_possible(self, token_id):
        """
        Check if we hold BOTH YES and NO tokens for a market. 
        If so, 'unmint' or redeem the pairs for $1.00 each.
        """
        match_id = self.token_pairs.get(token_id)
        if not match_id:
            return
            
        # We can unmint based on the MIN inventory of the pair
        # Ensure we don't unmint what is currently 'locked' in pending SELL orders
        avail_t1 = self.positions.get(token_id, 0.0) - self.locked_positions.get(token_id, 0.0)
        avail_t2 = self.positions.get(match_id, 0.0) - self.locked_positions.get(match_id, 0.0)
        
        common = min(avail_t1, avail_t2)
        if common > 0.0001:
            # Redeem! 1 share of YES + 1 share of NO = $1.00 USDC
            self.positions[token_id] -= common
            self.positions[match_id] -= common
            self.virtual_balance += common
            
            # Log the UNMINT event for both sides to keep the CSV synchronized
            self.trade_logger.log_event(token_id, "UNMINT", 1.0, common, 0.0, self.virtual_balance)
            self.trade_logger.log_event(match_id, "UNMINT", 1.0, common, 0.0, self.virtual_balance)
            
            logger.info(f"[PAPER] UNMINT: Redeemed {common:.2f} pairs for ${common:.2f} USDC.")

    def get_collateral_ratio(self):

        """Returns percentage of total book value (balance + collateral) currently locked."""
        total_book = self.virtual_balance + self.locked_balance
        if total_book == 0: return 0.0
        return self.locked_balance / total_book
        
    def set_token_fee_config(self, token_id, fee_type="crypto"):
        """Sets fee parameters based on market category."""
        if fee_type.lower() == "crypto":
            self.token_fees[token_id] = {"rate": 0.25, "exp": 2}
        elif fee_type.lower() == "sports":
            self.token_fees[token_id] = {"rate": 0.0175, "exp": 1}
        else:
            self.token_fees[token_id] = {"rate": 0.0, "exp": 0} # No fees

    def add_order(self, token_id, side, price, size):
        side = side.upper()
        
        # In Polymarket, "Shorting" YES means you are buying NO, or Minting 1 YES & 1 NO for $1.00 then selling the YES.
        # To mirror real-world Conditional Token AMM trading, if we want to "SELL" a token we don't have,
        # we realistically must pay $1 per share to mint the complete set, and then sell the token_id side.
        # 
        # For simplicity in pure CLOB tracking context: we allow SELLs but we charge the full $1.00 per share 
        # collateral from virtual_balance to 'mint' the opposite side if inventory is missing.
        
        if side == "SELL":
            avail_pos = self.positions.get(token_id, 0.0) - self.locked_positions.get(token_id, 0.0)
            short_size = max(0.0, size - avail_pos)
            
            if short_size > 0:
                # We must "mint" the difference. Cost = $1.00 per share.
                mint_cost = short_size * 1.0 
                avail_bal = self.virtual_balance - self.locked_balance
                if mint_cost > avail_bal + 1e-4:
                    return {"status": "error", "message": f"Insufficient USDC to collateralize synthetic short. Have ${avail_bal:.2f}, need ${mint_cost:.2f}."}
                
                # Lock the USDC required to collateralize the short mint
                self.locked_balance += mint_cost
                
            self.locked_positions[token_id] = self.locked_positions.get(token_id, 0.0) + size
        else:
            cost = size * float(price)
            avail_bal = self.virtual_balance - self.locked_balance
            if cost > avail_bal + 1e-4:
                return {"status": "error", "message": f"Insufficient USDC balance. Have ${avail_bal:.2f}, need ${cost:.2f}."}
            self.locked_balance += cost
            
        order_id = f"virtual_{uuid.uuid4().hex[:8]}"
        order = {
            "id": order_id,
            "token_id": token_id,
            "side": side,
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
            
            # Unlock constrained resources
            if order["side"] == "BUY":
                self.locked_balance = max(0.0, self.locked_balance - (order["size"] * order["price"]))
            else:
                self.locked_positions[order["token_id"]] = max(0.0, self.locked_positions.get(order["token_id"], 0.0) - order["size"])
                # Also unlock any collateral tied up in synthetic minting if this sell was canceled
                avail_pos = self.positions.get(order["token_id"], 0.0)
                if order["size"] > avail_pos:
                    unmint_collateral = (order["size"] - avail_pos) * 1.0
                    self.locked_balance = max(0.0, self.locked_balance - unmint_collateral)
                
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
                
                # Update virtual resources based on execution
                if order["side"] == "BUY":
                    # Unlock the original cost we estimated
                    locked_cost = actual_size * order["price"]
                    self.locked_balance -= locked_cost
                    self.locked_balance = max(0.0, self.locked_balance)
                    
                    # Deduct the REAL cost from virtual balance (which includes fee and exact fill price)
                    actual_cost = (actual_size * fill_price) + fee_usdc
                    self.virtual_balance -= actual_cost
                    
                    # Update weighted average cost for BUYs
                    current_size = self.positions.get(token_id, 0.0)
                    current_avg = self.avg_cost.get(token_id, 0.0)
                    
                    if current_size == 0:
                        self.avg_cost[token_id] = fill_price
                        self.entry_timestamps[token_id] = time.time()
                    else:
                        # Simple weighted average
                        new_total_cost = (current_size * current_avg) + (actual_size * fill_price)
                        self.avg_cost[token_id] = new_total_cost / (current_size + actual_size)
                    
                    # Add shares
                    self.positions[token_id] = current_size + actual_size
                else:
                    # Check if this SELL requires minting (synthetic shorting)
                    avail_pos = self.positions.get(token_id, 0.0)
                    short_size = max(0.0, actual_size - avail_pos)
                    
                    if short_size > 0:
                        # We must mint short_size complete sets at $1.00 each
                        mint_cost = short_size * 1.0
                        
                        # Unlock the collateral we reserved
                        self.locked_balance = max(0.0, self.locked_balance - mint_cost)
                        self.virtual_balance -= mint_cost
                        
                        # We now possess short_size of token_id (which we immediately sell)
                        # AND short_size of the complementary token (which we hold as pure intrinsic value)
                        match_id = self.token_pairs.get(token_id)
                        if match_id:
                            self.positions[match_id] = self.positions.get(match_id, 0.0) + short_size
                            # Log the MINT event for BOTH sides to ensure state reconstruction accuracy
                            self.trade_logger.log_event(token_id, "MINT", 1.0, short_size, 0.0, self.virtual_balance)
                            self.trade_logger.log_event(match_id, "MINT", 1.0, short_size, 0.0, self.virtual_balance)
                            logger.info(f"[PAPER] MINT: Locked $1.00 USDC to mint 1 share of {token_id} and {match_id}.")
                        
                        # Artificially bump position so subtraction works seamlessly
                        self.positions[token_id] = self.positions.get(token_id, 0.0) + short_size
                        
                    # Selling: unlock the shares we held back
                    self.locked_positions[token_id] = max(0.0, self.locked_positions.get(token_id, 0.0) - actual_size)
                    
                    # Deduct the shares from our physical inventory
                    self.positions[token_id] -= actual_size
                    
                    # Add dollars (Selling token we own, or token we just synthetically minted)
                    proceeds = (actual_size * fill_price) - fee_usdc
                    self.virtual_balance += proceeds
                
                # If position is now zero, clear the tracking stats
                if self.positions.get(token_id, 0.0) <= 0.0001:
                    self.avg_cost[token_id] = 0.0
                    self.entry_timestamps.pop(token_id, None)

                self.trade_logger.log_trade(fill_record, self.virtual_balance)
                logger.info(f"[PAPER] {order['status']}: {actual_size:.2f} of {token_id} @ ${fill_price:.4f}. Fee: ${fee_usdc:.4f} USDC. V-Balance: ${self.virtual_balance:.2f} Pos: {self.positions.get(token_id, 0.0):.2f}")
                
                # After fill, check if we can unmint/redeem any pairs
                self._unmint_if_possible(token_id)

        return filled_this_tick

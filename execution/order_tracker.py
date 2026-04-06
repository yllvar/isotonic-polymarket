import uuid
import logging
import time
import os
import asyncio
from decimal import Decimal, ROUND_HALF_UP

from data.trade_logger import TradeLogger

logger = logging.getLogger(__name__)

class OrderTracker:
    """
    In-memory matching engine for walk-forward backtesting.
    Simulates limit order executions against live WebSocket L2 streams.
    """
    MAX_HISTORY = 1000 # Keep only latest 1000 orders in memory to prevent leaks
    
    def __init__(self, trade_log_path=None, load_state=True):
        if trade_log_path is None:
            trade_log_path = os.getenv("TRADE_LOG_PATH", "logs/paper_trades.csv")
        data_lake = os.getenv("DATA_LAKE_PATH", "")
        if data_lake and not os.path.isabs(trade_log_path):
            trade_log_path = os.path.join(data_lake, trade_log_path)
        self.pending_orders = {}
        self.filled_orders = []
        self.canceled_orders = []
        self.virtual_balance = Decimal("1000.0")
        self.locked_balance = Decimal("0.0")
        self.positions = {}
        self.locked_positions = {}
        self.virtual_pnl = 0.0
        self.trade_logger = TradeLogger(filename=trade_log_path)
        self.token_fees = {} # token_id -> {"rate": float, "exp": int}
        self.token_pairs = {} # token_id -> matching_token_id (YES <-> NO)
        self.avg_cost = {} # token_id -> float (weighted average entry)
        self.entry_timestamps = {} # token_id -> float
        self.entry_model_prob = {} # token_id -> float (model probability at entry)
        self.entry_regime = {} # token_id -> str (trading regime at entry)
        self.lock = asyncio.Lock()
        
        # Resume state from CSV if it exists (skip in test mode or if balance reset is requested)
        # If PAPER_BALANCE_RESET=true is set, start fresh with $1000 balance
        should_reset_balance = os.getenv("PAPER_BALANCE_RESET", "").lower() in ("true", "1", "yes", "t")
        if load_state and not should_reset_balance:
            self._load_state(trade_log_path)
        elif should_reset_balance:
            logger.info("[TRACKER] PAPER_BALANCE_RESET=true detected. Starting with fresh $1000 balance, NOT loading from CSV.")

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
            self.virtual_balance = Decimal(str(df['VirtualBalance'].iloc[-1]))
            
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

    async def _unmint_if_possible(self, token_id, current_time=None):
        """
        Check if we hold BOTH YES and NO tokens for a market. 
        If so, 'unmint' or redeem the pairs for $1.00 each.
        """
        async with self.lock:
            if current_time is None: current_time = time.time()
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
                common_dec = Decimal(str(common))
                self.positions[token_id] -= common
                self.positions[match_id] -= common
                self.virtual_balance += common_dec
                
                # Log the UNMINT event for both sides to keep the CSV synchronized
                await self.trade_logger.log_event(token_id, "UNMINT", 1.0, common, 0.0, float(self.virtual_balance), timestamp=current_time)
                await self.trade_logger.log_event(match_id, "UNMINT", 1.0, common, 0.0, float(self.virtual_balance), timestamp=current_time)
                
                logger.info(f"[PAPER] UNMINT: Redeemed {common:.2f} pairs for ${common:.2f} USDC.")

    async def handle_settlement(self, token_id, outcome_price, current_time=None):
        """
        Payout winning contracts at settlement.
        outcome_price is 1.0 for WIN, 0.0 for LOSS.
        """
        if token_id not in self.positions:
            return
            
        if current_time is None: current_time = time.time()
        
        shares = self.positions.pop(token_id)
        payout = Decimal(str(shares)) * Decimal(str(outcome_price))
        
        # Get entry info before clearing
        entry_price = self.avg_cost.pop(token_id, 0.0)
        entry_time = self.entry_timestamps.pop(token_id, current_time)
        entry_model_prob = self.entry_model_prob.pop(token_id, None)
        entry_regime = self.entry_regime.pop(token_id, None)
        
        if payout > 0:
            self.virtual_balance += payout
            logger.info(f"[BENCH] SETTLEMENT: {token_id} resolved to {outcome_price}. Payout: ${payout:.2f} USDC.")
        else:
            logger.info(f"[BENCH] SETTLEMENT: {token_id} resolved to {outcome_price}. Portfolio position expired worthless.")
        
        # Log the settlement event
        await self.trade_logger.log_event(token_id, "SETTLEMENT", float(outcome_price), float(shares), 0.0, float(self.virtual_balance), timestamp=current_time)
        
        # Log the exit with P&L for model accuracy tracking
        if entry_price > 0 and shares > 0:
            # Determine side based on position sign
            side = "LONG" if shares > 0 else "SHORT"
            
            # Calculate P&L at settlement
            if side == "LONG":
                pnl = (outcome_price - entry_price) * shares
                pnl_pct = (outcome_price - entry_price) / entry_price if entry_price > 0 else 0
            else:  # SHORT
                pnl = (entry_price - outcome_price) * shares
                pnl_pct = (entry_price - outcome_price) / entry_price if entry_price > 0 else 0
            
            # Log to realized trades
            await self.trade_logger.log_exit(
                token_id=token_id,
                side=side,
                entry_time=entry_time,
                entry_price=entry_price,
                exit_time=current_time,
                exit_price=outcome_price,
                size=abs(shares),
                pnl=pnl,
                pnl_pct=pnl_pct,
                exit_reason="SETTLEMENT",
                model_prob_entry=entry_model_prob,
                regime=entry_regime
            )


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

    def calculate_slippage_fill_price(self, token_id, orderbook, side, limit_price, size):
        """
        Calculate actual fill price by walking the orderbook (like real trading).
        This simulates realistic slippage in paper trading.
        
        Args:
            token_id: Token identifier for logging
            orderbook: OrderBook object with asks/bids
            side: "BUY" or "SELL" 
            limit_price: The limit price for the order
            size: Order size in shares
            
        Returns:
            Tuple of (fill_price, actual_size) - actual_size may be less than requested if insufficient liquidity
        """
        from core.config import PAPER_SLIPPAGE_TOLERANCE
        
        if not orderbook:
            logger.warning(f"[SLIPPAGE] No orderbook provided for {token_id}, using limit price (NO SLIPPAGE)")
            return limit_price, size
            
        target_book = orderbook.asks if side == "BUY" else orderbook.bids
        if not target_book:
            logger.warning(f"[SLIPPAGE] No {'asks' if side == 'BUY' else 'bids'} in orderbook for {token_id}, using limit price (NO SLIPPAGE)")
            return limit_price, size
        
        # Calculate worst acceptable price (limit + tolerance)
        # For BUY: worst price = limit * (1 + tolerance) - pay more than limit
        # For SELL: worst price = limit * (1 - tolerance) - accept less than limit
        if side == "BUY":
            worst_price = limit_price * (1 + PAPER_SLIPPAGE_TOLERANCE)
        else:
            worst_price = limit_price * (1 - PAPER_SLIPPAGE_TOLERANCE)
            
        sorted_prices = sorted(target_book.keys())
        if side == "SELL":
            sorted_prices.reverse()  # SELL fills against highest bids first
            
        remaining_size = size
        total_filled_cost = 0.0
        
        for p in sorted_prices:
            # Check worst acceptable price (allows slippage up to tolerance)
            if side == "BUY" and p > worst_price:
                break
            if side == "SELL" and p < worst_price:
                break
                
            available_at_p = float(target_book[p])
            fill_at_level = min(remaining_size, available_at_p)
            
            total_filled_cost += fill_at_level * p
            remaining_size -= fill_at_level
            
            if remaining_size <= 0:
                break
                
        actual_size = size - remaining_size
        if actual_size <= 0:
            best_price = sorted_prices[0] if sorted_prices else 'none'
            worst_acceptable = worst_price
            ask_sample = str(dict(list(target_book.items())[:3])) if target_book else "empty"
            logger.warning(f"[SLIPPAGE] No fill: best={best_price}, worst_acc={worst_acceptable:.4f}, limit={limit_price:.4f}, asks={ask_sample}")
            return limit_price, 0  # No fill possible
            
        fill_price = total_filled_cost / actual_size
        logger.warning(f"[SLIPPAGE] Filled: {actual_size}/{size} @ {fill_price:.4f} (limit={limit_price:.4f})")
        return fill_price, actual_size

    async def add_order(self, token_id, side, price, size, current_time=None, orderbook=None, model_prob=None, regime=None, exit_reason=None):
        async with self.lock:
            side = side.upper()
            if current_time is None: current_time = time.time()
            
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
                    mint_cost = Decimal(str(short_size)) * Decimal("1.0") 
                    avail_bal = self.virtual_balance - self.locked_balance
                    if mint_cost > avail_bal + Decimal("1e-4"):
                        return {"status": "error", "message": f"Insufficient USDC to collateralize synthetic short. Have ${avail_bal:.2f}, need ${mint_cost:.2f}."}
                    
                    # Lock the USDC required to collateralize the short mint
                    self.locked_balance += mint_cost
                    
                self.locked_positions[token_id] = self.locked_positions.get(token_id, 0.0) + size
            else:
                cost = Decimal(str(size)) * Decimal(str(price))
                avail_bal = self.virtual_balance - self.locked_balance
                if cost > avail_bal + Decimal("1e-4"):
                    return {"status": "error", "message": f"Insufficient USDC balance. Have ${avail_bal:.2f}, need ${cost:.2f}."}
                self.locked_balance += cost
                
            order_id = f"virtual_{uuid.uuid4().hex[:8]}"
            order = {
                "id": order_id,
                "token_id": token_id,
                "side": side,
                "price": float(price),
                "size": float(size),
                "timestamp": current_time,
                "status": "PENDING",
                "model_prob": model_prob,
                "regime": regime,
                "exit_reason": exit_reason
            }
            self.pending_orders[order_id] = order
            
            # For paper trading with realistic slippage:
            # If orderbook provided to add_order, calculate slippage-adjusted price
            # and store it with the order. Then process_tick will use it.
            slippage_fill_price = None
            slippage_actual_size = None
            if orderbook is not None:
                slippage_fill_price, slippage_actual_size = self.calculate_slippage_fill_price(
                    token_id, orderbook, side, float(price), float(size)
                )
                order["slippage_fill_price"] = slippage_fill_price
                order["slippage_actual_size"] = slippage_actual_size
                if slippage_actual_size <= 0:
                    logger.warning(f"[PAPER] No fill possible - insufficient liquidity at limit price ${price:.3f}")
                    del self.pending_orders[order_id]
                    return {"status": "error", "message": "Insufficient liquidity"}
                if slippage_actual_size < float(size):
                    logger.info(f"[PAPER] Partial fill expected: {slippage_actual_size:.2f}/{size:.2f} shares")
            
            # Log order placement
            if slippage_fill_price is not None:
                slip_pct = abs(slippage_fill_price - price)/price*100
                logger.info(f"[PAPER] Order placed: {side} {size:.2f} shares of {token_id} @ ${price:.3f} (slippage adj: ${slippage_fill_price:.4f}, {slip_pct:.1f}%)")
            else:
                logger.info(f"[PAPER] Order placed: {side} {size:.2f} shares of {token_id} @ ${price:.3f} (no orderbook - limit price)")
            
            # For paper trading: execute immediately at limit price (market order simulation)
            # This ensures orders fill without waiting for orderbook matching
            # Use slippage-adjusted price if available, otherwise use limit price
            fill_price = slippage_fill_price if slippage_fill_price is not None else float(price)
            actual_size = slippage_actual_size if slippage_actual_size is not None else float(size)
            
            # Create a synthetic fill record
            fill_record = {
                "id": order_id,
                "token_id": token_id,
                "side": side,
                "fill_price": fill_price,
                "actual_size": actual_size,
                "fee_usdc": float(self.calculate_fee(token_id, actual_size, fill_price)),
                "fill_time": current_time
            }
            self.filled_orders.append(fill_record)
            
            # Update balance and positions
            size_dec = Decimal(str(actual_size))
            price_dec = Decimal(str(fill_price))
            fee_usdc = Decimal(str(fill_record["fee_usdc"]))
            
            if side == "BUY":
                self.virtual_balance -= (size_dec * price_dec) + fee_usdc
                self.positions[token_id] = self.positions.get(token_id, 0.0) + actual_size
            else:  # SELL
                self.virtual_balance += (size_dec * price_dec) - fee_usdc
                self.positions[token_id] = self.positions.get(token_id, 0.0) - actual_size
            
            # Clear pending order
            del self.pending_orders[order_id]
            
            # Log to CSV
            await self.trade_logger.log_trade(fill_record, float(self.virtual_balance))
            slipnote = f", slippage: {abs(fill_price - price)/price*100:.2f}%" if slippage_fill_price else ""
            logger.info(f"[PAPER] FILLED: {side} {actual_size:.2f} @ ${fill_price:.4f}{slipnote}, Balance: ${float(self.virtual_balance):.2f}")
            
            return {"status": "success", "order_id": order_id, "filled": True}

    def get_pending_size(self, token_id, side):
        """Calculates total shares of a token currently in the PENDING state for a specific side."""
        total = 0.0
        for order in self.pending_orders.values():
            if order["token_id"] == token_id and order["side"].upper() == side.upper():
                total += order["size"]
        return total

    async def cancel_order(self, order_id):
        async with self.lock:
            if order_id in self.pending_orders:
                order = self.pending_orders.pop(order_id)
                
                # Unlock constrained resources
                if order["side"] == "BUY":
                    self.locked_balance = max(Decimal("0.0"), self.locked_balance - (Decimal(str(order["size"])) * Decimal(str(order["price"]))))
                else:
                    self.locked_positions[order["token_id"]] = max(0.0, self.locked_positions.get(order["token_id"], 0.0) - order["size"])
                    # Also unlock any collateral tied up in synthetic minting if this sell was canceled
                    avail_pos = self.positions.get(order["token_id"], 0.0)
                    if order["size"] > avail_pos:
                        unmint_collateral = Decimal(str(order["size"] - avail_pos)) * Decimal("1.0")
                        self.locked_balance = max(Decimal("0.0"), self.locked_balance - unmint_collateral)
                    
                order["status"] = "CANCELED"
                self.canceled_orders.append(order)
                
                # Prevent memory leaks: cap history
                if len(self.canceled_orders) > self.MAX_HISTORY:
                    self.canceled_orders.pop(0)
                    
                logger.info(f"[PAPER] Order canceled: {order_id}")
                return {"status": "success"}
            return {"status": "error", "message": "Order not found"}

    def calculate_fee(self, token_id, size, price):
        """
        Implementation of the Polymarket fee formula:
        fee = C * p * feeRate * (p * (1 - p))^exponent
        """
        config = self.token_fees.get(token_id, {"rate": 0.25, "exp": 2}) # Default to crypto
        rate = Decimal(str(config["rate"]))
        exponent = config["exp"]
        
        if rate == 0:
            return Decimal("0.0")
        
        p = Decimal(str(price))
        prob_factor = p * (Decimal("1.0") - p)
        if prob_factor < 0: prob_factor = Decimal("0.0")
        
        fee = Decimal(str(size)) * p * rate * (prob_factor ** exponent)
        return fee.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP) if fee > 0 else Decimal("0.0")

    async def process_tick(self, token_id, book, current_time=None):
        """
        Evaluates pending orders against the live L2 order book depth.
        Uses IOC (Immediate-Or-Cancel) semantics.
        """
        async with self.lock:
            if current_time is None: current_time = time.time()
            if not self.pending_orders:
                return []

            filled_this_tick = []
            # Use list() to avoid dictionary changed size during iteration errors
            for o_id, order in list(self.pending_orders.items()):
                if order["token_id"] != token_id:
                    continue
                
                remaining_size = order["size"]
                total_filled_cost = 0.0
                levels_walked = 0
                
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
                        break
                        
                if levels_walked > 0:
                    actual_size = order["size"] - remaining_size
                    fill_price = total_filled_cost / actual_size
                    
                    # Calculate Fees
                    fee_usdc = self.calculate_fee(token_id, actual_size, fill_price)
                    
                    # Record fill record 
                    fill_record = {
                        "id": o_id,
                        "token_id": token_id,
                        "side": order["side"],
                        "fill_price": float(fill_price),
                        "actual_size": float(actual_size),
                        "fee_usdc": float(fee_usdc),
                        "fill_time": current_time
                    }
                    self.filled_orders.append(fill_record)
                    
                    # Prevent memory leaks: cap history
                    if len(self.filled_orders) > self.MAX_HISTORY:
                        self.filled_orders.pop(0)

                    # IOC: always remove from pending after first match attempt
                    filled_this_tick.append(o_id)
                    del self.pending_orders[o_id]
                    
                    if remaining_size <= 0.001:
                        order["status"] = "FILLED"
                    else:
                        order["status"] = "IOC_PARTIAL"
                        # Unlock resources reserved for the unfilled remainder
                        unfilled = Decimal(str(remaining_size))
                        if order["side"] == "BUY":
                            self.locked_balance = max(Decimal("0.0"), self.locked_balance - (unfilled * Decimal(str(order["price"]))))
                        else:
                            self.locked_positions[token_id] = max(
                                0.0, self.locked_positions.get(token_id, 0.0) - float(unfilled)
                            )
                            # Also unlock minting collateral for unfilled synthetic short portion
                            avail_pos = self.positions.get(token_id, 0.0)
                            total_ordered = order["size"]  # Original size before any fill
                            original_short = max(0.0, total_ordered - avail_pos)
                            filled_short = max(0.0, actual_size - avail_pos)
                            unfilled_short = Decimal(str(max(0.0, original_short - filled_short)))
                            if unfilled_short > 0:
                                self.locked_balance = max(Decimal("0.0"), self.locked_balance - (unfilled_short * Decimal("1.0")))
                    
                    # Update virtual resources based on execution
                    actual_size_dec = Decimal(str(actual_size))
                    fill_price_dec = Decimal(str(fill_price))
                    
                    if order["side"] == "BUY":
                        # Unlock the original cost we estimated
                        locked_cost = actual_size_dec * Decimal(str(order["price"]))
                        self.locked_balance -= locked_cost
                        self.locked_balance = max(Decimal("0.0"), self.locked_balance)
                        
                        # Deduct the REAL cost from virtual balance (which includes fee and exact fill price)
                        actual_cost = (actual_size_dec * fill_price_dec) + fee_usdc
                        self.virtual_balance -= actual_cost
                        
                        # Update weighted average cost for BUYs
                        current_size = self.positions.get(token_id, 0.0)
                        current_avg = self.avg_cost.get(token_id, 0.0)
                        
                        if current_size == 0:
                            self.avg_cost[token_id] = float(fill_price_dec)
                            self.entry_timestamps[token_id] = current_time
                            # Store model_prob and regime for tracking
                            self.entry_model_prob[token_id] = order.get("model_prob")
                            self.entry_regime[token_id] = order.get("regime")
                        else:
                            # Simple weighted average
                            new_total_cost = (Decimal(str(current_size)) * Decimal(str(current_avg))) + (actual_size_dec * fill_price_dec)
                            self.avg_cost[token_id] = float(new_total_cost / Decimal(str(current_size + actual_size)))
                        
                        # Add shares
                        self.positions[token_id] = current_size + actual_size
                    else:
                        # Check if this SELL requires minting (synthetic shorting)
                        avail_pos = self.positions.get(token_id, 0.0)
                        short_size = max(0.0, actual_size - avail_pos)
                        
                        if short_size > 0:
                            # We must mint short_size complete sets at $1.00 each
                            mint_cost = Decimal(str(short_size)) * Decimal("1.0")
                            
                            # Unlock the collateral we reserved
                            self.locked_balance = max(Decimal("0.0"), self.locked_balance - mint_cost)
                            self.virtual_balance -= mint_cost
                            
                            # We now possess short_size of token_id (which we immediately sell)
                            # AND short_size of the complementary token (which we hold as pure intrinsic value)
                            match_id = self.token_pairs.get(token_id)
                            if match_id:
                                self.positions[match_id] = self.positions.get(match_id, 0.0) + short_size
                                # Log the MINT event for BOTH sides to ensure state reconstruction accuracy
                                await self.trade_logger.log_event(token_id, "MINT", 1.0, short_size, 0.0, float(self.virtual_balance))
                                await self.trade_logger.log_event(match_id, "MINT", 1.0, short_size, 0.0, float(self.virtual_balance))
                                logger.info(f"[PAPER] MINT: Locked $1.00 USDC to mint 1 share of {token_id} and {match_id}.")
                            
                            # Artificially bump position so subtraction works seamlessly
                            self.positions[token_id] = self.positions.get(token_id, 0.0) + short_size
                            
                        # Selling: unlock the shares we held back
                        self.locked_positions[token_id] = max(0.0, self.locked_positions.get(token_id, 0.0) - actual_size)
                        
                        # Deduct the shares from our physical inventory
                        self.positions[token_id] -= actual_size
                        
                        # Add dollars (Selling token we own, or token we just synthetically minted)
                        proceeds = (actual_size_dec * fill_price_dec) - fee_usdc
                        self.virtual_balance += proceeds
                    
                    # If position is now zero, clear the tracking stats
                    if self.positions.get(token_id, 0.0) <= 0.0001:
                        # Log the exit with P&L before clearing
                        entry_price = self.avg_cost.get(token_id, 0.0)
                        entry_time = self.entry_timestamps.get(token_id, current_time)
                        entry_model_prob = self.entry_model_prob.get(token_id)
                        entry_regime = self.entry_regime.get(token_id)
                        
                        if entry_price > 0 and entry_time:
                            # Determine side based on original position
                            side = "LONG" if self.positions.get(token_id, 0.0) >= 0 else "SHORT"
                            
                            # Calculate P&L
                            if side == "LONG":
                                pnl = (float(fill_price) - entry_price) * actual_size
                                pnl_pct = (float(fill_price) - entry_price) / entry_price if entry_price > 0 else 0
                            else:  # SHORT
                                pnl = (entry_price - float(fill_price)) * actual_size
                                pnl_pct = (entry_price - float(fill_price)) / entry_price if entry_price > 0 else 0
                            
                            # Get exit reason from order if available
                            exit_reason = order.get("exit_reason", "UNKNOWN")
                            
                            # Log to realized trades
                            await self.trade_logger.log_exit(
                                token_id=token_id,
                                side=side,
                                entry_time=entry_time,
                                entry_price=entry_price,
                                exit_time=current_time,
                                exit_price=float(fill_price),
                                size=actual_size,
                                pnl=pnl,
                                pnl_pct=pnl_pct,
                                exit_reason=exit_reason,
                                model_prob_entry=entry_model_prob,
                                regime=entry_regime
                            )
                        
                        self.avg_cost[token_id] = 0.0
                        self.entry_timestamps.pop(token_id, None)
                        self.entry_model_prob.pop(token_id, None)
                        self.entry_regime.pop(token_id, None)

                    await self.trade_logger.log_trade(fill_record, float(self.virtual_balance))
                    logger.info(f"[PAPER] {order['status']}: {actual_size:.2f} of {token_id} @ ${fill_price:.4f}. Fee: ${fee_usdc:.4f} USDC. V-Balance: ${float(self.virtual_balance):.2f} Pos: {self.positions.get(token_id, 0.0):.2f}")
                    
                    # After fill, check if we can unmint/redeem any pairs
                    await self._unmint_if_possible(token_id, current_time=current_time)
                else:
                    # No levels matched — for IOC, also remove the order
                    # (no matchable liquidity at this limit price)
                    pass  # Keep in pending; only cancel on actual match attempt

            return filled_this_tick

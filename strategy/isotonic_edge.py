import logging
import asyncio
import time
import traceback
import queue
from features.incremental import IncrementalFeatures
from models.inference import PolymarketModel
from execution.order_manager import OrderManager

logger = logging.getLogger(__name__)

def is_momentum_sufficient(momentum_5, momentum_20, min_m5=0.02, min_m20=0.03):
    """Check if momentum exceeds thresholds."""
    return abs(momentum_5) > min_m5 or abs(momentum_20) > min_m20

class IsotonicEdgeStrategy:
    """
    Main strategy that glues together local orderbook events, incremental
    feature engineering, asynchronous sentiment fetching, and order execution.
    """
    def __init__(self, model_path_or_model, markets_meta, sentiment_queue=None, is_bench=False, order_manager=None):
        import joblib
        from core.config import MODEL_PATH
        
        if isinstance(model_path_or_model, str):
            self.model_path = model_path_or_model
            model = joblib.load(model_path_or_model)
        else:
            self.model_path = MODEL_PATH
            model = model_path_or_model
            
        tokens = [m["token_id"] for m in markets_meta]
        self.inference = PolymarketModel(model)
        self.feature_engines = {t: IncrementalFeatures(t) for t in tokens}
        self.sentiment_queue = sentiment_queue
        self.is_bench = is_bench
        self.order_manager = order_manager if order_manager else OrderManager()
        
        # Track which tokens are YES vs NO and link matching pairs. 
        self.token_is_yes = {}
        for m in markets_meta:
            t_id = m["token_id"]
            self.token_is_yes[t_id] = m.get("is_yes", True)
            if m.get("match_token_id"):
                self.order_manager.set_token_pair(t_id, m["match_token_id"])
        
        # Per-token trade cooldown to prevent spamming the book on every tick
        self.last_order_time = {t: 0 for t in tokens}
        
        # Bind the callback so OrderManager can order a brain-swap after retraining
        self.order_manager.on_model_retrained_callback = self.reload_model
        
        # Cache for latest asynchronous sentiment scores
        self.current_sentiment = {t: 0.0 for t in tokens}
        self.current_mids = {t: 0.5 for t in tokens}
        
        # Cache for latest edge results (to support Stale Signal detection)
        self.latest_edge = {t: None for t in tokens}
        
        # Loop health monitoring
        self.loop_heartbeat = {
            "risk_guard": time.time(),
            "redemption": time.time(),
            "sentiment": time.time()
        }
        
        # Start background loops if not in bench mode
        if not self.is_bench:
            asyncio.create_task(self.risk_guard_loop())
            asyncio.create_task(self.redemption_loop())

    def reload_model(self):
        """Triggered automatically via callback when 425 downtime successfully performs a background retraining."""
        import joblib
        try:
            logger.info(f"Hot-reloading newly calibrated model from {self.model_path} into Inference engine...")
            model = joblib.load(self.model_path)
            self.inference = PolymarketModel(model)
            logger.info("Model hot-reloaded successfully! Proceeding with fresh probabilities.")
        except Exception as e:
            logger.error(f"Failed to hot-reload model: {e}")

    def _update_sentiment(self):
        """Non-blocking poll of the multiprocessing sentiment queue"""
        while True:
            try:
                scores = self.sentiment_queue.get_nowait()
                self.loop_heartbeat["sentiment"] = time.time()
                for t, score in scores.items():
                    self.current_sentiment[t] = score
            except queue.Empty:
                break
            except Exception as e:
                logger.error(f"Error reading sentiment queue: {e}")
                break

    async def on_market_update(self, token, orderbook, current_time=None):
        """
        Called every time a new websocket L2 update arrives.
        Executes in O(1) time without blocking the event loop.
        """
        # 1. Update from out-of-band NLP model (skip in bench if no queue)
        if self.sentiment_queue:
            self._update_sentiment()
        
        if current_time is None: current_time = time.time()
        
        # Cross virtual limit orders if running Walk-Forward Paper Trading engine
        if hasattr(self.order_manager, "process_tick"):
            await self.order_manager.process_tick(token, orderbook, current_time=current_time)
            
        mid = orderbook.mid
        self.current_mids[token] = mid
        spread = orderbook.spread
        
        # 2. Sequential feature engineering
        features_dict = self.feature_engines[token].update(mid, spread)
        if features_dict is None:
            # Need more data to populate initial rolling windows
            return
        
        # Skip tiny/illiquid markets - avoid trading on markets < MIN_MARKET_PRICE
        from core.config import MIN_MARKET_PRICE, MIN_LIQUIDITY
        if not (MIN_MARKET_PRICE <= mid <= (1 - MIN_MARKET_PRICE)):
            # Market too close to 0 or 1 - skip
            return
        
        # Option E: Skip markets with extreme spreads OR extreme mid-to-edge gaps
        # Evidence: spread > 20% OR gap from mid to edge > 10% leads to rejections
        MAX_SPREAD = 0.15  # 15% spread threshold (stricter for high-conviction)
        MAX_GAP_FROM_MID = 0.10  # 10% gap from mid to edge
        
        if spread > MAX_SPREAD:
            logger.debug(f"Skipping {token}: spread={spread:.2%} > {MAX_SPREAD:.0%} (illiquid)")
            return
        
        # Check gap from mid to best bid/ask (asymmetric liquidity)
        best_bid = max(orderbook.bids.keys()) if orderbook.bids else 0
        best_ask = min(orderbook.asks.keys()) if orderbook.asks else 1
        
        if mid > 0:
            bid_gap = (mid - best_bid) / mid
            ask_gap = (best_ask - mid) / mid
            
            if bid_gap > MAX_GAP_FROM_MID or ask_gap > MAX_GAP_FROM_MID:
                logger.debug(f"Skipping {token}: bid_gap={bid_gap:.2%}, ask_gap={ask_gap:.2%} > {MAX_GAP_FROM_MID:.0%}")
                return
        
        # Check we have enough data points before trading (cold start)
        # The feature engine requires 50 spreads, 30 mids, 14 diffs, 50 volumes
        # If any feature is still at default/zero, we may not have enough data yet
        # But we also don't want to block trading entirely - model can work with small values
        # Only block if ALL key features are exactly zero (clear cold start)
        all_features_near_zero = (
            features_dict.get("momentum_5", 1) == 0 and
            features_dict.get("momentum_20", 1) == 0 and
            features_dict.get("vol_10", 1) == 0
        )
        if all_features_near_zero:
            # Clear cold start - skip this tick
            return
            
        sentiment = self.current_sentiment.get(token, 0.0)
        is_yes = self.token_is_yes.get(token, True)
        
        # 3. Model Inference (GBM + Isotonic Calibration)
        edge_result = self.inference.predict_edge(features_dict, mid, sentiment, is_yes=is_yes)
        
        # 4. Hard-Coded Mean Reversion Overlay (Alpha Lean)
        # Based on audit: mean_revert has -0.17 correlation with target returns.
        # We apply a conservative 0.2x multiplier to the raw mean_revert deviation
        # to calculate a 'Mean Reversion Edge' overlay.
        mr_deviation = features_dict["mean_revert"]
        mr_edge = -0.2 * mr_deviation # If price is 5c BELOW mean, add +1% edge.
        
        # Adjusted fields
        if edge_result:
            current_edge = edge_result["edge_bps"] / 10000.0
            combined_edge = current_edge + mr_edge
            
            # 5. Safety Guardrails & Signal Update
            from core.config import (
                MIN_SIGNAL_EDGE, MAX_EDGE_BPS, MAX_KELLY_FRACTION,
                MIN_VOLATILITY, MIN_MOMENTUM_5, MIN_MOMENTUM_20, MIN_EDGE_BPS_FILTER,
                MIN_MEAN_REVERT, MEAN_REVERT_EDGE_MULT, USE_MEAN_REVERT_IN_FLAT
            )
            
            # REGIEM DETECTION
            momentum_5 = features_dict.get("momentum_5", 0)
            momentum_20 = features_dict.get("momentum_20", 0)
            vol_10 = abs(features_dict.get("vol_10", 0))
            mean_revert = features_dict.get("mean_revert", 0)
            abs_momentum = max(abs(momentum_5), abs(momentum_20))
            abs_mean_revert = abs(mean_revert)
            
            # Detect market regime
            is_moving = abs_momentum > MIN_MOMENTUM_5 or abs(momentum_20) > MIN_MOMENTUM_20
            has_mean_revert_opportunity = abs_mean_revert > MIN_MEAN_REVERT
            has_volatility = vol_10 > MIN_VOLATILITY
            
            # Determine regime and signal
            signal = "NO_TRADE"
            regime = "NO_SIGNAL"
            model_prob = edge_result.get("model_prob", 0.5)
            
            if has_volatility and is_moving:
                # REGIME: Moving market - use directional model
                regime = "MOVING"
                model_prob_float = float(model_prob)
                if model_prob_float >= 0.5 + MIN_SIGNAL_EDGE:
                    # Model predicts UP → BUY_YES (buy YES token regardless of which token we're looking at)
                    signal = "BUY_YES"
                elif model_prob_float <= 0.5 - MIN_SIGNAL_EDGE:
                    # Model predicts DOWN → BUY_NO (buy NO token/sell YES token regardless of which token)
                    signal = "BUY_NO"
            elif USE_MEAN_REVERT_IN_FLAT and has_mean_revert_opportunity and has_volatility:
                # REGIME: Flat market - use mean reversion
                # If price is BELOW mean (mean_revert < 0), expect UP → BUY_YES
                # If price is ABOVE mean (mean_revert > 0), expect DOWN → BUY_NO
                regime = "MEAN_REVERT"
                mr_edge = abs_mean_revert * MEAN_REVERT_EDGE_MULT * 10000  # Convert to bps
                combined_edge = mr_edge / 10000.0
                
                # Apply MIN_EDGE_BPS_FILTER for high-conviction requirement
                if mr_edge < MIN_EDGE_BPS_FILTER:
                    regime = "NO_SIGNAL"
                    signal = "NO_TRADE"
                    logger.debug(f"Skipping {token[:20]}... - MR low confidence (edge={mr_edge:.0f} bps < {MIN_EDGE_BPS_FILTER})")
                elif mean_revert < -MIN_MEAN_REVERT:
                    # Price below mean - expect to revert UP → BUY_YES
                    signal = "BUY_YES"
                    edge_result["edge_bps"] = round(mr_edge, 1)
                elif mean_revert > MIN_MEAN_REVERT:
                    # Price above mean - expect to revert DOWN → BUY_NO
                    signal = "BUY_NO"
                    edge_result["edge_bps"] = round(mr_edge, 1)
            elif has_volatility:
                # REGIME: Low volatility but have some movement - use model with sentiment
                regime = "SENTIMENT"
                model_prob_float = float(model_prob)
                if model_prob_float >= 0.5 + MIN_SIGNAL_EDGE:
                    # Model predicts UP → BUY_YES
                    signal = "BUY_YES"
                elif model_prob_float <= 0.5 - MIN_SIGNAL_EDGE:
                    # Model predicts DOWN → BUY_NO
                    signal = "BUY_NO"
            else:
                # REGIME: Flat market - check if strong sentiment can still drive signal
                regime = "SENTIMENT_ONLY"
                model_prob_float = float(model_prob)
                if model_prob_float >= 0.5 + MIN_SIGNAL_EDGE:
                    signal = "BUY_YES"
                elif model_prob_float <= 0.5 - MIN_SIGNAL_EDGE:
                    signal = "BUY_NO"
                else:
                    regime = "NO_SIGNAL"
                    signal = "NO_TRADE"
                    logger.debug(f"Skipping {token[:20]}... - no regime (m5={momentum_5:.4f}, m20={momentum_20:.4f}, mr={mean_revert:.4f}, vol={vol_10:.6f})")
                edge_result["signal"] = signal
                edge_result["regime"] = regime
            
            # Apply stricter filters for moving market regime
            if regime in ("MOVING", "SENTIMENT", "SENTIMENT_ONLY"):
                current_edge_bps = edge_result.get("edge_bps", 0)
                if regime == "MOVING":
                    if not has_volatility:
                        logger.debug(f"Skipping {token[:20]}... - no volatility (vol={vol_10:.6f})")
                        signal = "NO_TRADE"
                    elif not is_momentum_sufficient(momentum_5, momentum_20):
                        logger.debug(f"Skipping {token[:20]}... - no momentum (m5={momentum_5:.4f}, m20={momentum_20:.4f})")
                        signal = "NO_TRADE"
                    elif abs(current_edge_bps) < MIN_EDGE_BPS_FILTER:
                        logger.debug(f"Skipping {token[:20]}... - low confidence (edge={current_edge_bps:.0f} bps)")
                        signal = "NO_TRADE"
                    else:
                        combined_edge = current_edge_bps / 10000.0
            
            # Don't overwrite signal if it was already set to NO_TRADE by filters
            # Only set edge_bps for valid signals
            if signal != "NO_TRADE":
                edge_result["signal"] = signal
            edge_result["regime"] = regime
            
            # Calculate Kelly based on edge
            edge_bps = edge_result.get("edge_bps", 0)
            if edge_bps != 0 and 0 < mid < 1:
                combined_edge = edge_bps / 10000.0
                new_kelly = abs(combined_edge) / (mid * (1 - mid))
                edge_result["kelly_size"] = round(max(0, min(new_kelly, MAX_KELLY_FRACTION)), 4)
        
        self.latest_edge[token] = edge_result
        
        # 6. Trigger execution with per-token cooldown (60s)
        if edge_result and edge_result["signal"] != "NO_TRADE":
            if current_time - self.last_order_time.get(token, 0) >= 60:
                # Log orderbook state for debugging price mismatch
                best_bid = max(orderbook.bids.keys()) if orderbook.bids else 0.0
                best_ask = min(orderbook.asks.keys()) if orderbook.asks else 1.0
                logger.warning(f"[ORDERBOOK DEBUG] token={token[:20]}, mid={mid:.4f}, best_bid={best_bid:.4f}, best_ask={best_ask:.4f}, asks={dict(list(orderbook.asks.items())[:3])}")
                
                # Update cooldown IMMEDIATELY before await to block microsecond re-entry
                self.last_order_time[token] = current_time
                logger.info(f"TRADE SIGNAL for {token}: {edge_result}")
                await self.order_manager.execute_trade_signal(token, edge_result, current_time=current_time, orderbook=orderbook)
            else:
                logger.debug(f"Trade blocked by cooldown for {token}: {current_time - self.last_order_time.get(token, 0)}s < 60s")
        elif edge_result:
            logger.debug(f"No trade signal for {token}: signal={edge_result.get('signal')}")
        else:
            logger.debug(f"No edge result for {token}")

    async def risk_guard_loop(self):
        """
        Proactive risk management loop that runs every 5 minutes.
        Checks for Take Profit, Stop Loss, and Stale Signals.
        """
        logger.info("Risk Guard loop started.")
        while True:
            try:
                await asyncio.sleep(300) # 5 minutes
                self.loop_heartbeat["risk_guard"] = time.time()
                
                # Iterate over tokens we might have positions in
                for token in list(self.feature_engines.keys()):
                    stats = self.order_manager.get_position_stats(token)
                    if not stats or stats["size"] <= 0.001:
                        continue
                        
                    # Calculate unrealized PnL based on latest mid price
                    # Use getattr to safely audit for missing attributes without crashing the loop
                    engine = self.feature_engines[token]
                    curr_mid = getattr(engine, "last_mid", 0.0)
                    
                    if curr_mid == 0:
                        logger.debug(f"Skipping risk audit for {token}: No mid price received yet.")
                        continue
                    
                    avg_cost = stats["avg_cost"]
                    pnl_pct = (curr_mid - avg_cost) / avg_cost if avg_cost > 0 else 0
                    
                    # 1. Take Profit (+20% gain -> Scale out 33%)
                    if pnl_pct >= 0.20:
                        await self.order_manager.close_position(token, pct=0.33, label="TAKE_PROFIT")
                        continue # Don't double-trigger
                        
                    # 2. Stop Loss (-15% loss -> Exit 100%)
                    if pnl_pct <= -0.15:
                        await self.order_manager.close_position(token, pct=1.0, label="STOP_LOSS")
                        continue
                        
                    # 3. Stale Signal: No edge for > 1 hour
                    if stats["age_seconds"] >= 3600:
                        edge_res = self.latest_edge.get(token)
                        edge_bps = abs(edge_res["edge_bps"]) if edge_res else 0
                        if edge_bps < 200: # 200 bps = 2%
                            await self.order_manager.close_position(token, pct=1.0, label="STALE_EXIT")
                            continue

                    # 4. Dust Cleaning: Liquidate positions worth less than MIN_POSITION_VALUE (e.g. $2.00)
                    from core.config import MIN_POSITION_VALUE
                    mtm_val = stats["size"] * curr_mid
                    if mtm_val < MIN_POSITION_VALUE and stats["age_seconds"] > 300: # Wait 5m before cleaning
                        await self.order_manager.close_position(token, pct=1.0, label="DUST_CLEANUP")
                            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"CRITICAL: Error in Risk Guard loop: {e}\n{traceback.format_exc()}")

    async def redemption_loop(self):
        """
        Background worker that periodically checks for YES/NO pairs to unmint/merge.
        This reclaims USDC capital locked in complementary tokens.
        """
        logger.info("Liquidity Redemption loop started.")
        while True:
            try:
                await asyncio.sleep(60) # Run every minute
                self.loop_heartbeat["redemption"] = time.time()
                
                if not self.order_manager.tracker:
                    continue
                    
                # We iterate over the ENTIRE inventory, not just active tokens
                # to ensure we reclaim cash from old/inactive markets.
                inventory_tokens = list(self.order_manager.tracker.positions.keys())
                
                seen_pairs = set()
                for token in inventory_tokens:
                    if token in seen_pairs:
                        continue
                        
                    # Trigger redemption check (OrderManager will decide if it can unmint)
                    await self.order_manager.redeem_positions(token)
                    
                    # Track matched pairs to avoid double checking in this tick
                    match_id = self.order_manager.tracker.token_pairs.get(token)
                    if match_id:
                        seen_pairs.add(match_id)
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"CRITICAL: Error in Redemption loop: {e}\n{traceback.format_exc()}")

import logging
import asyncio
import time
import traceback
from features.incremental import IncrementalFeatures
from execution.order_manager import OrderManager

logger = logging.getLogger(__name__)

class MeanReversionStrategy:
    """
    Simple mean reversion strategy that trades only at z_score extremes.
    
    Key insight from data analysis:
    - z_score < -2 (price VERY LOW) → +2.75% future return
    - z_score > 2 (price VERY HIGH) → -2.18% future return
    - Correlation: -0.18 (p < 0.001)
    
    No ML model needed - just trade the extremes.
    """
    def __init__(self, markets_meta, is_bench=False, order_manager=None):
        tokens = [m["token_id"] for m in markets_meta]
        self.feature_engines = {t: IncrementalFeatures(t) for t in tokens}
        self.is_bench = is_bench
        self.order_manager = order_manager if order_manager else OrderManager()
        
        self.token_is_yes = {}
        for m in markets_meta:
            t_id = m["token_id"]
            self.token_is_yes[t_id] = m.get("is_yes", True)
            if m.get("match_token_id"):
                self.order_manager.set_token_pair(t_id, m["match_token_id"])
        
        self.last_order_time = {t: 0 for t in tokens}
        self.current_mids = {t: 0.5 for t in tokens}
        self.latest_edge = {t: None for t in tokens}
        
        self.loop_heartbeat = {
            "risk_guard": time.time(),
            "redemption": time.time()
        }
        
        if not self.is_bench:
            asyncio.create_task(self.risk_guard_loop())
            asyncio.create_task(self.redemption_loop())

    async def on_market_update(self, token, orderbook, current_time=None):
        """Called every time a new websocket L2 update arrives."""
        if current_time is None:
            current_time = time.time()
            
        if hasattr(self.order_manager, "process_tick"):
            await self.order_manager.process_tick(token, orderbook, current_time=current_time)
            
        mid = orderbook.mid
        spread = orderbook.spread
        self.current_mids[token] = mid
        
        features_dict = self.feature_engines[token].update(mid, spread)
        if features_dict is None:
            return
        
        z_score = features_dict.get("z_score", 0)
        mean_revert = features_dict.get("mean_revert", 0)
        
        if not self._should_trade(mid, spread, z_score, orderbook):
            return
        
        signal = "NO_TRADE"
        edge_bps = 0
        
        if z_score < -2:
            signal = "BUY_YES"
            edge_bps = abs(z_score) * 500
        elif z_score > 2:
            signal = "BUY_NO"
            edge_bps = abs(z_score) * 500
        
        if signal == "NO_TRADE":
            return
        
        edge_result = {
            "signal": signal,
            "edge_bps": edge_bps,
            "z_score": z_score,
            "mean_revert": mean_revert,
            "regime": "MEAN_REVERT",
            "market_price": mid
        }
        
        if mid > 0 and mid < 1:
            kelly = abs(z_score) * 0.01
            kelly = max(0.01, min(kelly, 0.05))
            edge_result["kelly_size"] = round(kelly, 4)
        
        self.latest_edge[token] = edge_result
        
        if current_time - self.last_order_time.get(token, 0) >= 60:
            self.last_order_time[token] = current_time
            logger.info(f"MEAN_REVERT SIGNAL for {token}: z={z_score:.2f}, signal={signal}, edge={edge_bps}bps")
            await self.order_manager.execute_trade_signal(token, edge_result, current_time=current_time, orderbook=orderbook)
        else:
            logger.debug(f"Trade blocked by cooldown for {token}")

    def _should_trade(self, mid, spread, z_score, orderbook):
        """Apply liquidity and price filters."""
        from core.config import MIN_MARKET_PRICE, MAX_SPREAD, MAX_GAP_FROM_MID
        
        if not (MIN_MARKET_PRICE <= mid <= (1 - MIN_MARKET_PRICE)):
            return False
        
        if spread > MAX_SPREAD:
            return False
        
        best_bid = max(orderbook.bids.keys()) if orderbook.bids else 0
        best_ask = min(orderbook.asks.keys()) if orderbook.asks else 1
        
        if mid > 0 and (best_bid > 0 or best_ask < 1):
            bid_gap = (mid - best_bid) / mid if best_bid > 0 else 0
            ask_gap = (best_ask - mid) / mid if best_ask < 1 else 0
            if bid_gap > MAX_GAP_FROM_MID or ask_gap > MAX_GAP_FROM_MID:
                return False
        
        return True

    async def risk_guard_loop(self):
        """Proactive risk management loop."""
        logger.info("Risk Guard loop started (Mean Reversion Strategy).")
        while True:
            try:
                await asyncio.sleep(300)
                self.loop_heartbeat["risk_guard"] = time.time()
                
                for token in list(self.feature_engines.keys()):
                    stats = self.order_manager.get_position_stats(token)
                    if not stats or stats["size"] <= 0.001:
                        continue
                    
                    engine = self.feature_engines[token]
                    curr_mid = getattr(engine, "last_mid", 0.0)
                    
                    if curr_mid == 0:
                        continue
                    
                    avg_cost = stats["avg_cost"]
                    pnl_pct = (curr_mid - avg_cost) / avg_cost if avg_cost > 0 else 0
                    
                    if pnl_pct >= 0.20:
                        await self.order_manager.close_position(token, pct=0.33, label="TAKE_PROFIT")
                        continue
                    
                    if pnl_pct <= -0.15:
                        await self.order_manager.close_position(token, pct=1.0, label="STOP_LOSS")
                        continue
                    
                    if stats["age_seconds"] >= 3600:
                        edge_res = self.latest_edge.get(token)
                        z = abs(edge_res["z_score"]) if edge_res else 0
                        if z < 2:
                            await self.order_manager.close_position(token, pct=1.0, label="STALE_EXIT")
                            continue
                    
                    from core.config import MIN_POSITION_VALUE
                    mtm_val = stats["size"] * curr_mid
                    if mtm_val < MIN_POSITION_VALUE and stats["age_seconds"] > 300:
                        await self.order_manager.close_position(token, pct=1.0, label="DUST_CLEANUP")
                            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"CRITICAL: Error in Risk Guard loop: {e}\n{traceback.format_exc()}")

    async def redemption_loop(self):
        """Background worker for YES/NO pair redemption."""
        logger.info("Liquidity Redemption loop started (Mean Reversion Strategy).")
        while True:
            try:
                await asyncio.sleep(60)
                self.loop_heartbeat["redemption"] = time.time()
                
                if not self.order_manager.tracker:
                    continue
                    
                inventory_tokens = list(self.order_manager.tracker.positions.keys())
                
                seen_pairs = set()
                for token in inventory_tokens:
                    if token in seen_pairs:
                        continue
                    await self.order_manager.redeem_positions(token)
                    match_id = self.order_manager.tracker.token_pairs.get(token)
                    if match_id:
                        seen_pairs.add(match_id)
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"CRITICAL: Error in Redemption loop: {e}\n{traceback.format_exc()}")

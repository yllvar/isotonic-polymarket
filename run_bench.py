import os
import asyncio
import logging
import pandas as pd
import time
from decimal import Decimal
from data.episode_manager import EpisodeManager
from strategy.isotonic_edge import IsotonicEdgeStrategy
from execution.order_manager import OrderManager
from data.websocket_client import OrderBook
from core.utils import select_dynamic_markets

# Set Bench Mode to disable live features
os.environ["PAPER_TRADE"] = "1"
os.environ["BENCH_MODE"] = "1"
os.environ["TRADE_LOG_PATH"] = "logs/bench_trades.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BenchRunner")

async def run_bench(days=1, overrides=None):
    """
    Unified Bench Runner for PredictionMarketBench-style backtesting.
    Replays historical episodes and calculates performance.
    
    :param overrides: dict of config overrides (e.g. {"MIN_SIGNAL_EDGE": 0.20})
    """
    if overrides:
        for k, v in overrides.items():
            os.environ[k] = str(v)
            # Apply to config modules if they are already imported
            import core.config
            if hasattr(core.config, k):
                setattr(core.config, k, v)

    # 1. Prepare Data
    manager = EpisodeManager()
    end_ts = time.time()
    start_ts = end_ts - (days * 86400)
    
    logger.info(f"--- Starting Bench Session: Replaying {days} days of history ---")
    episode = manager.get_episode(start_ts, end_ts)
    snapshots = episode["snapshots"]
    settlements = episode["settlements"]
    
    if snapshots.empty:
        logger.error("No snapshots found in data lake for selected window.")
        return

    # 2. Setup Agent
    # We use a real strategy instance but inject a bench-mode OrderManager
    markets_meta = select_dynamic_markets()
    strategy = IsotonicEdgeStrategy(
        model_path_or_model="live_model.pkl",
        markets_meta=markets_meta,
        sentiment_queue=None,
        is_bench=True
    )
    
    # Override OrderManager to use a clean tracker for the bench
    order_manager = OrderManager()
    order_manager.tracker.virtual_balance = Decimal("100.0") # Starting bench capital
    strategy.order_manager = order_manager
    
    # 3. Replay Loop
    logger.info(f"Replaying {len(snapshots)} ticks...")
    
    # Group by timestamp to process tokens 'simultaneously' per tick
    for ts, group in snapshots.groupby("timestamp"):
        for _, row in group.iterrows():
            token_id = row["token_id"]
            
            # Construct a synthetic OrderBook for the tracker
            book = OrderBook(token_id)
            book.bids = {row["best_bid"]: 1000.0} # Assume 1000 shares depth at best price
            book.asks = {row["best_ask"]: 1000.0}
            
            # Inject sentiment if present
            strategy.current_sentiment[token_id] = row.get("sentiment", 0.0)
            
            # Process market update deterministically
            await strategy.on_market_update(token_id, book, current_time=ts)

    # 4. Handle Settlements
    logger.info("--- Replay Complete. Processing Settlements ---")
    
    # Map condition_id to list of token_ids
    cond_to_tokens = {}
    for m in markets_meta:
        cid = m.get("condition_id")
        if cid:
            if cid not in cond_to_tokens:
                cond_to_tokens[cid] = []
            cond_to_tokens[cid].append(m["token_id"])

    # Process settlements using the mapping
    for _, row in settlements.iterrows():
        cond_id = row["condition_id"]
        outcome = row["outcome_price"]
        ts = row["timestamp"]
        
        if cond_id in cond_to_tokens:
            for t_id in cond_to_tokens[cond_id]:
                # In binary YES/NO markets:
                # If outcome is 1.0 (YES won), YES pays 1.0, NO pays 0.0
                # If outcome is 0.0 (NO won), YES pays 0.0, NO pays 1.0
                is_yes = next((m["is_yes"] for m in markets_meta if m["token_id"] == t_id), True)
                payout_price = outcome if is_yes else (1.0 - outcome)
                
                await order_manager.tracker.handle_settlement(t_id, payout_price, current_time=ts)

    # 5. Calculate Mark-to-Market (MTM) for open positions
    mtm_value = Decimal("0.0")
    for t_id, size in order_manager.tracker.positions.items():
        if size > 0:
            # Get last known price from snapshots or book
            last_price = strategy.current_mids.get(t_id, 0.5) # Default to 0.5 if unknown
            val = Decimal(str(size)) * Decimal(str(last_price))
            mtm_value += val
            logger.info(f"Open Position: {t_id} | Size: {size:.2f} | Price: {last_price:.4f} | Value: ${val:.2f}")

    final_bal = order_manager.tracker.virtual_balance
    total_equity = final_bal + mtm_value
    total_pnl = total_equity - Decimal("100.0")
    pnl_pct = (total_pnl / Decimal("100.0")) * 100
    
    return {
        "final_cash": float(final_bal),
        "open_value": float(mtm_value),
        "total_equity": float(total_equity),
        "total_pnl": float(total_pnl),
        "pnl_pct": float(pnl_pct),
        "fill_count": len(order_manager.tracker.filled_orders)
    }

if __name__ == "__main__":
    import sys
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    asyncio.run(run_bench(days))

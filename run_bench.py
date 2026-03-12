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

async def run_bench(days=1):
    """
    Unified Bench Runner for PredictionMarketBench-style backtesting.
    Replays historical episodes and calculates performance.
    """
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
    # Link condition_id to token_id using markets_meta
    cond_to_token = {}
    for m in markets_meta:
        # We need the conditionId. select_dynamic_markets doesn't return conditionId currently.
        # This is a gap we should fix in select_dynamic_markets or episode_manager.
        # For now, we'll try to find settlement for the token_id if we had it.
        pass

    # Simplified settlement: payout tokens based on available settlement records
    for _, row in settlements.iterrows():
        cond_id = row["condition_id"]
        outcome = row["outcome_price"]
        ts = row["timestamp"]
        
        # Find which tokens in our inventory belong to this condition
        # (This is approximate until we have conditionId mappings)
        for t_id in list(order_manager.tracker.positions.keys()):
            # Best effort match check
            if t_id in cond_id: # Usually conditionId is a hash, and tokenIds are derived
                order_manager.tracker.handle_settlement(t_id, outcome, current_time=ts)

    # 5. Final Reporting
    final_bal = float(order_manager.tracker.virtual_balance)
    total_pnl = final_bal - 100.0
    pnl_pct = (total_pnl / 100.0) * 100
    
    print("\n" + "="*40)
    print(" PREDICTION MARKET BENCH REPORT ")
    print("="*40)
    print(f"Start Time:  {pd.to_datetime(start_ts, unit='s')}")
    print(f"End Time:    {pd.to_datetime(end_ts, unit='s')}")
    print(f"Starting Cap: $100.00 USDC")
    print(f"Final Equity: ${final_bal:.2f} USDC")
    print(f"Total PnL:    ${total_pnl:.2f} ({pnl_pct:+.2f}%)")
    print(f"Fill Count:   {len(order_manager.tracker.filled_orders)}")
    print("="*40)

if __name__ == "__main__":
    import sys
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    asyncio.run(run_bench(days))

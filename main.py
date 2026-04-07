import asyncio
import logging
import os
import signal
import sys
import time
from core.config import setup_logging

# Ensure persistent directories exist
data_lake = os.getenv("DATA_LAKE_PATH", "")
if data_lake:
    os.makedirs(os.path.join(data_lake, "logs"), exist_ok=True)
    print(f"Created persistent data lake directory: {data_lake}/logs")
import numpy as np
import requests

from data.websocket_client import PolyWebsocketClient
from models.sentiment_worker import SentimentWorker
from strategy.isotonic_edge import IsotonicEdgeStrategy
from strategy.mean_reversion import MeanReversionStrategy
from strategy.event_driven_strategy import EventDrivenStrategy
from strategy.whale_strategy import WhaleStrategy
from sklearn.ensemble import GradientBoostingClassifier
from harvester import SQLiteHarvester
from core.utils import select_dynamic_markets

logger = logging.getLogger(__name__)

USE_SIMPLE_MEAN_REVERSION = os.getenv("USE_SIMPLE_MEAN_REVERSION", "False").lower() in ("true", "1", "yes", "t")
USE_EVENT_DRIVEN = os.getenv("USE_EVENT_DRIVEN", "False").lower() in ("true", "1", "yes", "t")
USE_WHALE = os.getenv("USE_WHALE", "False").lower() in ("true", "1", "yes", "t")

# Track task execution for clean shutdown
running = True

def signal_handler():
    global running
    logger.info("Shutdown signal received")
    running = False

async def main():
    setup_logging()
    
    # 1. Dynamic Market Selection
    markets_meta = select_dynamic_markets()
    token_id_list = [m["token_id"] for m in markets_meta]
    market_context_dict = {m["token_id"]: m.get("question", "crypto") for m in markets_meta}
    logger.info(f"Selected tokens to track: {token_id_list}")
    
    # 2. Start NLP / FinBERT Sentiment Worker (only for ML strategy)
    sentiment_worker = None
    if USE_EVENT_DRIVEN:
        logger.info("Using EVENT-DRIVEN strategy (no ML model, no sentiment worker)")
    elif USE_WHALE:
        logger.info("Using WHALE strategy (no ML model, no sentiment worker)")
    elif not USE_SIMPLE_MEAN_REVERSION:
        sentiment_worker = SentimentWorker(market_context_dict)
        sentiment_worker.start()
    
    # 3. Init Model and Strategy
    if USE_SIMPLE_MEAN_REVERSION:
        logger.info("Using SIMPLE MEAN REVERSION strategy (no ML model)")
        strategy = MeanReversionStrategy(markets_meta)
    elif USE_EVENT_DRIVEN:
        logger.info("Using EVENT-DRIVEN strategy for election markets")
        strategy = EventDrivenStrategy(markets_meta)
    elif USE_WHALE:
        logger.info("Using WHALE FOLLOWING strategy")
        from py_clob_client.client import ClobClient
        from core.config import PRIVATE_KEY, WALLET_ADDRESS
        
        # Initialize CLOB client for whale monitoring
        client = ClobClient(
            "https://clob.polymarket.com/",
            chain_id=137,
            key=PRIVATE_KEY
        )
        strategy = WhaleStrategy(
            markets_meta,
            client=client,
            whale_threshold=float(os.getenv("WHALE_THRESHOLD", "50000")),
            confidence_min=float(os.getenv("WHALE_CONFIDENCE", "0.6")),
            position_size_pct=float(os.getenv("WHALE_POSITION_SIZE", "0.02"))
        )
    else:
        from core.config import MODEL_PATH
        import joblib
        
        if not MODEL_PATH:
            raise RuntimeError("CRITICAL: MODEL_PATH is not configured. Bot cannot start without a trained model.")
        
        logger.info(f"Loading model from {MODEL_PATH}...")
        model_instance = joblib.load(MODEL_PATH)
        
        try:
            import numpy as np
            test_pred = model_instance.predict_proba(np.array([[0.0] * 12]))  # 12 features
            if test_pred is None or len(test_pred) != 1 or test_pred.shape[1] != 2:
                raise RuntimeError("Model validation failed - invalid predict_proba output shape")
            logger.info(f"Model validation passed. Test prediction: {test_pred}")
        except Exception as e:
            raise RuntimeError(f"CRITICAL: Model validation failed: {e}")
            
        strategy = IsotonicEdgeStrategy(model_instance, markets_meta, sentiment_worker.score_queue)
    
    # 4. Configure Paper Trading Fees (Walk-Forward Realism)
    for m in markets_meta:
        strategy.order_manager.set_token_fee_config(m["token_id"], m["fee_type"])

    # 5. Init Websocket client
    ws_client = PolyWebsocketClient(token_id_list, callback=strategy.on_market_update)
    
    # 6. Initialize Background SQLite Harvester
    logger.info("Initializing Continuous SQLite Data Logger...")
    sentiment_queue = sentiment_worker.score_queue if sentiment_worker else None
    harvester = SQLiteHarvester(token_id_list, sentiment_queue, snapshot_freq_sec=30)
    
    # We monkey-patch the websocket callback to hit BOTH the Strategy and the Harvester
    original_callback = ws_client.callback
    async def joint_callback(token_id, book):
        await harvester.on_market_update(token_id, book)
        if original_callback:
           await original_callback(token_id, book)
    
    ws_client.callback = joint_callback
    
    # Run the WS client and Harvester Loop as background tasks
    ws_task = asyncio.create_task(ws_client.connect())
    harvest_task = asyncio.create_task(harvester.run_harvester_loop())
    
    # Wait loop
    try:
        check_count = 0
        while running:
            await asyncio.sleep(1)
            check_count += 1
            
            # Every 60 seconds, check component health
            if check_count >= 60:
                check_count = 0
                now = time.time()
                
                # Check Risk Guard
                rg_age = now - strategy.loop_heartbeat.get("risk_guard", 0)
                if rg_age > 600: # 10 minutes (it runs every 5 mins)
                    logger.critical(f"HEALTH ALERT: Risk Guard loop has stalled! Last check-in {rg_age:.0f}s ago.")
                
                # Check Redemption
                red_age = now - strategy.loop_heartbeat.get("redemption", 0)
                if red_age > 180: # 3 minutes (it runs every 1 min)
                    logger.critical(f"HEALTH ALERT: Redemption loop has stalled! Last check-in {red_age:.0f}s ago.")
                
                # Check Sentiment Worker pulse (it updates every 300s)
                if sentiment_worker:
                    sent_age = now - strategy.loop_heartbeat.get("sentiment", 0)
                    if sent_age > 900: # 15 minutes
                        logger.critical(f"HEALTH ALERT: Sentiment data is stale! Last update {sent_age:.0f}s ago.")
                
                # Check Websocket Heartbeat
                ws_age = now - ws_client.last_heartbeat
                if ws_age > 60: # No data for 60 seconds is suspicious for top tokens
                    logger.warning(f"HEALTH WARNING: Websocket idle for {ws_age:.0f}s. Possible connection stall.")
                
                # Check Sentiment Worker process
                if sentiment_worker and (not sentiment_worker.process or not sentiment_worker.process.is_alive()):
                    logger.critical("HEALTH ALERT: SentimentWorker process has died!")
                
                logger.info("--- CORE HEALTH CHECK CLEAN ---")
    finally:
        logger.info("Stopping websocket client...")
        ws_client.stop()
        await ws_task
        
        if sentiment_worker:
            logger.info("Stopping sentiment NLP worker...")
            sentiment_worker.stop()
        
        logger.info("Closing SQLite Data Lake Connection...")
        harvester.close()
        await harvest_task
        
        # Walk-Forward Backtest Report
        if getattr(strategy.order_manager, "tracker", None):
            tracker = strategy.order_manager.tracker
            fills = len(tracker.filled_orders)
            logger.info("\n=== WALK-FORWARD BACKTEST SUMMARY ===")
            logger.info(f"Total simulated fills: {fills}")
            logger.info(f"Start Virtual Bankroll: $100.00")
            logger.info(f"End Virtual Bankroll:   ${tracker.virtual_balance:.2f}")
            logger.info("=====================================\n")
            
        logger.info("Clean shutdown completed.")

if __name__ == "__main__":
    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

import asyncio
import logging
import signal
import sys
from core.config import setup_logging
import numpy as np
import requests

from data.websocket_client import PolyWebsocketClient
from models.sentiment_worker import SentimentWorker
from strategy.isotonic_edge import IsotonicEdgeStrategy
from sklearn.ensemble import GradientBoostingClassifier
from harvester import SQLiteHarvester

logger = logging.getLogger(__name__)

# Track task execution for clean shutdown
running = True

def signal_handler():
    global running
    logger.info("Shutdown signal received")
    running = False

class DummyModel(GradientBoostingClassifier):
    """
    Mock model for paper trading testing. In production, this would be a loaded
    CalibratedClassifierCV wrapping a GradientBoostingClassifier.
    """
    def predict_proba(self, X):
        import random
        # Randomly return a probability to simulate strategy triggering occasionally
        score = random.uniform(0.45, 0.55)
        return np.array([[1 - score, score]])

def select_dynamic_markets():
    """
    Fetches the highest volume / most profitable Polymarket questions dynamically.
    Returns list of dicts: {"token_id": str, "fee_type": str}
    """
    logger.info("Fetching dynamic markets from Gamma API...")
    try:
        res = requests.get("https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=10", timeout=10)
        res.raise_for_status()
        data = res.json()
        
        markets = data if isinstance(data, list) else data.get("data", [])
        
        import json
        selected_meta = []
        for m in markets:
            clob_tokens_str = m.get("clobTokenIds", "[]")
            category = m.get("category", "Crypto").lower()
            
            # Polymarket defines 'Sports' or 'Crypto' for fees
            fee_type = "crypto" if "crypto" in category else ("sports" if any(x in category for x in ["ncaab", "basketball", "soccer", "football"]) else "none")
            
            try:
                tokens = json.loads(clob_tokens_str)
                # Convention: first token is usually YES, second is NO
                if len(tokens) == 2:
                    t_yes, t_no = tokens[0], tokens[1]
                    selected_meta.append({
                        "token_id": t_yes,
                        "fee_type": fee_type,
                        "is_yes": True,
                        "match_token_id": t_no,
                        "question": m.get("question", "")
                    })
                    selected_meta.append({
                        "token_id": t_no,
                        "fee_type": fee_type,
                        "is_yes": False,
                        "match_token_id": t_yes,
                        "question": m.get("question", "")
                    })
                else:
                    for i, t in enumerate(tokens):
                        selected_meta.append({
                            "token_id": t,
                            "fee_type": fee_type,
                            "is_yes": (i == 0),
                            "question": m.get("question", "")
                        })
            except Exception:
                pass
                    
        if not selected_meta:
            logger.warning("No tokens parsed, falling back to mock.")
            return [{"token_id": "tok1", "fee_type": "crypto"}]
            
        return selected_meta[:10]
        
    except Exception as e:
        logger.error(f"Failed to fetch from Gamma API: {e}")
        return [{"token_id": "tok1", "fee_type": "crypto"}]

async def main():
    setup_logging()
    
    # 1. Dynamic Market Selection
    markets_meta = select_dynamic_markets()
    token_id_list = [m["token_id"] for m in markets_meta]
    market_context_dict = {m["token_id"]: m.get("question", "crypto") for m in markets_meta}
    logger.info(f"Selected tokens to track: {token_id_list}")
    
    # 2. Start NLP / FinBERT Sentiment Worker
    sentiment_worker = SentimentWorker(market_context_dict)
    sentiment_worker.start()
    
    # 3. Init Model and Strategy
    from core.config import MODEL_PATH
    import joblib
    
    if MODEL_PATH:
        try:
            logger.info(f"Loading model from {MODEL_PATH}...")
            # Real model loaded from pickle
            model_instance = joblib.load(MODEL_PATH)
        except Exception as e:
            logger.error(f"Failed to load model from {MODEL_PATH}: {e}")
            sys.exit(1)
    else:
        logger.warning("No MODEL_PATH defined. Using DummyModel for paper trading.")
        model_instance = DummyModel()
        
    strategy = IsotonicEdgeStrategy(model_instance, markets_meta, sentiment_worker.score_queue)
    
    # 4. Configure Paper Trading Fees (Walk-Forward Realism)
    for m in markets_meta:
        strategy.order_manager.set_token_fee_config(m["token_id"], m["fee_type"])

    # 5. Init Websocket client
    ws_client = PolyWebsocketClient(token_id_list, callback=strategy.on_market_update)
    
    # 6. Initialize Background SQLite Harvester
    logger.info("Initializing Continuous SQLite Data Logger...")
    harvester = SQLiteHarvester(token_id_list, sentiment_worker.score_queue, snapshot_freq_sec=30)
    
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
        while running:
            # We can also add periodic reporting or log heartbeat here
            await asyncio.sleep(1)
    finally:
        logger.info("Stopping websocket client...")
        ws_client.stop()
        await ws_task
        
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
            logger.info(f"Start Virtual Bankroll: $1000.00")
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

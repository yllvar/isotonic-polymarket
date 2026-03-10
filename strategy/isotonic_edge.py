import logging
from features.incremental import IncrementalFeatures
from models.inference import PolymarketModel
from execution.order_manager import OrderManager

logger = logging.getLogger(__name__)

class IsotonicEdgeStrategy:
    """
    Main strategy that glues together local orderbook events, incremental
    feature engineering, asynchronous sentiment fetching, and order execution.
    """
    def __init__(self, model_path_or_model, markets_meta, sentiment_queue):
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
        self.order_manager = OrderManager()
        
        # Track which tokens are YES vs NO and link matching pairs. 
        self.token_is_yes = {}
        for m in markets_meta:
            t_id = m["token_id"]
            self.token_is_yes[t_id] = m.get("is_yes", True)
            if m.get("match_token_id"):
                self.order_manager.set_token_pair(t_id, m["match_token_id"])
        
        # Bind the callback so OrderManager can order a brain-swap after 425 retraining
        self.order_manager.on_model_retrained_callback = self.reload_model
        
        # Cache for latest asynchronous sentiment scores
        self.current_sentiment = {t: 0.0 for t in tokens}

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
        import queue
        while True:
            try:
                scores = self.sentiment_queue.get_nowait()
                for t, score in scores.items():
                    self.current_sentiment[t] = score
            except queue.Empty:
                break
            except Exception as e:
                logger.error(f"Error reading sentiment queue: {e}")
                break

    async def on_market_update(self, token, orderbook):
        """
        Called every time a new websocket L2 update arrives.
        Executes in O(1) time without blocking the event loop.
        """
        # 1. Update from out-of-band NLP model
        self._update_sentiment()
        
        # Cross virtual limit orders if running Walk-Forward Paper Trading engine
        if hasattr(self.order_manager, "process_tick"):
            self.order_manager.process_tick(token, orderbook)
            
        mid = orderbook.mid
        spread = orderbook.spread
        
        # 2. Sequential feature engineering
        features_dict = self.feature_engines[token].update(mid, spread)
        if features_dict is None:
            # Need more data to populate initial rolling windows
            return
            
        sentiment = self.current_sentiment.get(token, 0.0)
        is_yes = self.token_is_yes.get(token, True)
        
        # 3. Model Inference (GBM + Isotonic Calibration)
        edge_result = self.inference.predict_edge(features_dict, mid, sentiment, is_yes=is_yes)
        
        # 4. Trigger execution if we have an edge
        if edge_result and edge_result["signal"] != "NO_TRADE":
            logger.info(f"TRADE SIGNAL for {token}: {edge_result}")
            await self.order_manager.execute_trade_signal(token, edge_result)

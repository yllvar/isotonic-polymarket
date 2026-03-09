import asyncio
import csv
import logging
import os
import signal
import time
import requests
import json
from queue import Empty

from core.config import setup_logging
from data.websocket_client import PolyWebsocketClient
from models.sentiment_worker import SentimentWorker

logger = logging.getLogger(__name__)

running = True

def signal_handler():
    global running
    logger.info("Shutdown signal received for data collection")
    running = False

def select_dynamic_tokens():
    """
    Fetches the highest volume active markets dynamically.
    """
    logger.info("Fetching dynamic markets from Gamma API...")
    try:
        res = requests.get("https://gamma-api.polymarket.com/events?active=true&closed=false&limit=20", timeout=10)
        res.raise_for_status()
        events = res.json()
        
        token_to_question = {}
        for event in events:
            event_title = event.get("title", "")
            markets = event.get("markets", [])
            for m in markets:
                if m.get("enableOrderBook", False) and m.get("active", False) and not m.get("closed", True):
                    question = m.get("question", event_title)
                    clob_tokens_str = m.get("clobTokenIds", "[]")
                    try:
                        tokens = json.loads(clob_tokens_str)
                        for t in tokens:
                            token_to_question[t] = question
                    except Exception:
                        pass
        # unique token ids, limit to 20 for data collection
        items = list(token_to_question.items())[:20]
        return {k: v for k, v in items}
        
    except Exception as e:
        logger.error(f"Failed to fetch from Gamma API: {e}")
        return []

class DataCollector:
    def __init__(self, token_ids, score_queue):
        self.token_ids = token_ids
        self.score_queue = score_queue
        # Default neutral sentiment per token
        self.latest_sentiments = {t: 0.0 for t in token_ids}
        
        self.output_file = "logs/historical_microstructure.csv"
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        
        file_exists = os.path.exists(self.output_file) and os.stat(self.output_file).st_size > 0
        
        self.csv_file = open(self.output_file, "a", newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        if not file_exists:
            self.csv_writer.writerow(["timestamp", "token_id", "best_bid", "best_ask", "mid", "spread", "sentiment"])

    def update_sentiment(self):
        # Drain the latest sentiment scores
        try:
            while not self.score_queue.empty():
                scores = self.score_queue.get_nowait()
                if isinstance(scores, dict):
                    self.latest_sentiments.update(scores)
        except Empty:
            pass

    async def on_market_update(self, token_id, book):
        self.update_sentiment()
        
        keys_bid = list(book.bids.keys())
        keys_ask = list(book.asks.keys())
        
        best_bid = max(keys_bid) if keys_bid else 0.0
        best_ask = min(keys_ask) if keys_ask else 1.0
        
        if best_bid == 0.0 and best_ask == 1.0:
            return # Skip empty unformed books
            
        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        
        self.csv_writer.writerow([
            time.time(),
            token_id,
            best_bid,
            best_ask,
            mid,
            spread,
            self.latest_sentiments.get(token_id, 0.0)
        ])
        
        # Periodically flush to disk in case of ungraceful exit
        self.csv_file.flush()

    def close(self):
        self.csv_file.close()

async def main():
    setup_logging()
    
    market_context_dict = select_dynamic_tokens()
    if not market_context_dict:
        logger.error("No tokens found to collect data for.")
        return
        
    logger.info(f"Starting background data collection for {len(market_context_dict)} tokens.")
    
    sentiment_worker = SentimentWorker(market_context_dict)
    sentiment_worker.start()
    
    tokens = list(market_context_dict.keys())
    collector = DataCollector(tokens, sentiment_worker.score_queue)
    ws_client = PolyWebsocketClient(tokens, callback=collector.on_market_update)
    
    ws_task = asyncio.create_task(ws_client.connect())
    
    try:
        while running:
            await asyncio.sleep(1)
    finally:
        logger.info("Stopping data collection...")
        ws_client.stop()
        await ws_task
        sentiment_worker.stop()
        collector.close()
        logger.info("Data collection shutdown cleanly.")

if __name__ == "__main__":
    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

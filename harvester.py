import asyncio
import logging
import signal
import time
import os
import sys
import sqlite3

# Ensure imports resolve easily
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.config import setup_logging
from data.websocket_client import PolyWebsocketClient
from models.sentiment_worker import SentimentWorker
from data.database import init_db, get_connection
from core.utils import select_dynamic_markets

logger = logging.getLogger(__name__)

# Control loop flag
running = True

def signal_handler():
    global running
    logger.info("Shutdown signal received for Data Harvester.")
    running = False

class SQLiteHarvester:
    """
    Subscribes to L2 Orderbooks and Sentiment queues, then flushes temporal state
    snapshots into the permanent SQLite Data Lake periodically.
    """
    def __init__(self, token_ids, score_queue, snapshot_freq_sec=30):
        self.token_ids = token_ids
        self.score_queue = score_queue
        self.snapshot_freq_sec = snapshot_freq_sec
        self.latest_sentiments = {t: 0.0 for t in token_ids}
        self.latest_books = {}
        
        # Initialize the db schema
        init_db()
        self.conn = get_connection()
        
    def update_sentiment(self):
        try:
            while not self.score_queue.empty():
                scores = self.score_queue.get_nowait()
                if isinstance(scores, dict):
                    self.latest_sentiments.update(scores)
        except Exception:
            pass

    async def on_market_update(self, token_id, book):
        # We simply mirror the most recent live order book locally
        self.latest_books[token_id] = book

    async def run_harvester_loop(self):
        """Periodically iterates all tracked tokens and writes a state snapshot to SQLite."""
        while running:
            self.update_sentiment()
            
            # Use discrete timestamp to force identical snapshots across tokens
            current_time = time.time()
            snapshot_count = 0
            
            # Handle closed database connection
            try:
                self.conn.execute("SELECT 1")
            except (sqlite3.ProgrammingError, sqlite3.OperationalError, AttributeError):
                logger.warning("Database connection closed, reconnecting...")
                self.conn = get_connection()
            
            cursor = self.conn.cursor()
            for token_id, book in self.latest_books.items():
                keys_bid = list(book.bids.keys())
                keys_ask = list(book.asks.keys())
                
                best_bid = max(keys_bid) if keys_bid else None
                best_ask = min(keys_ask) if keys_ask else None
                
                # We skip missing liquidity books from training datasets
                if best_bid is None or best_ask is None or best_bid == 0.0:
                    continue
                    
                mid = (best_bid + best_ask) / 2.0
                spread = best_ask - best_bid
                sentiment = self.latest_sentiments.get(token_id, 0.0)
                
                cursor.execute('''
                    INSERT INTO l2_snapshots (timestamp, token_id, best_bid, best_ask, mid_price, spread, sentiment)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (current_time, token_id, best_bid, best_ask, mid, spread, sentiment))
                
                snapshot_count += 1
                
            self.conn.commit()
            if snapshot_count > 0:
                logger.info(f"Harvester saved {snapshot_count} token snapshots to SQLite Data Lake.")
                
            # Sleep until next extraction interval
            for _ in range(self.snapshot_freq_sec):
                if not running:
                    break
                await asyncio.sleep(1)
                
    def close(self):
        self.conn.close()

async def start_pipeline():
    setup_logging()
    
    # Bootstrap live market context mapped to their exact context strings
    markets_meta = select_dynamic_markets()
    if not markets_meta:
        logger.error("No active markets found to harvest.")
        return
        
    market_context_dict = {m["token_id"]: m.get("question", "crypto") for m in markets_meta}
        
    tokens = list(market_context_dict.keys())
    logger.info(f"Harvester initializing sequence for {len(tokens)} highly active markets.")
    
    # Spin up Sentiment Pipeline Processor
    sentiment_worker = SentimentWorker(market_context_dict)
    sentiment_worker.start()
    
    # Hook our custom SQLite logic up directly passing the shared memory queue
    harvester = SQLiteHarvester(tokens, sentiment_worker.score_queue, snapshot_freq_sec=30)
    
    # Establish WebSocket Streams mapped to memory cache
    ws_client = PolyWebsocketClient(tokens, callback=harvester.on_market_update)
    ws_task = asyncio.create_task(ws_client.connect())
    
    # Run loop
    harvester_task = asyncio.create_task(harvester.run_harvester_loop())
    
    try:
        # Await completion logic
        await asyncio.gather(ws_task, harvester_task)
    except asyncio.CancelledError:
        pass
    finally:
        logger.info("Graceful Harvester daemon shutdown resolving...")
        running = False
        ws_client.stop()
        sentiment_worker.stop()
        harvester.close()
        logger.info("Safe SQLite closure confirmed.")

if __name__ == "__main__":
    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())
    try:
        asyncio.run(start_pipeline())
    except KeyboardInterrupt:
        pass

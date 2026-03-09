import pytest
import time
from models.sentiment_worker import SentimentWorker

def test_sentiment_worker_overload():
    """
    Simulates sending massive numbers of different markets for the BM25 indexer 
    to constantly score against live RSS scraped feeds to check for queue deadlocks.
    """
    # Create 50 unique market questions
    market_context = {f"token_{i}": f"Will event number {i} happen before November?" for i in range(50)}
    
    worker = SentimentWorker(market_context)
    worker.start()
    
    try:
        # Give the worker max 10 seconds to scrape news and BM25 index and push 50 scores
        scores_received = 0
        timeout_start = time.time()
        
        # In a real heavy load situation, the worker might take a few seconds
        # to process BM25s queries on 50 unique prompts
        while time.time() < timeout_start + 10:
            if not worker.score_queue.empty():
                scores = worker.score_queue.get()
                scores_received += len(scores)
                
                # Verify we got scores for all 50 tokens
                if scores_received >= 50:
                    break
            else:
                time.sleep(0.1)
                
        assert scores_received >= 50, f"Worker only processed {scores_received}/50 prompts before 10s timeout!"
        print(f"BM25 Sentiment Worker successfully processed {scores_received} prompt scores within hard timeout constraints.")
        
    finally:
        worker.stop()

import pytest
import time
from models.sentiment_worker import SentimentWorker
import multiprocessing as mp

from unittest.mock import patch

def test_sentiment_worker_lifecycle():
    with patch("requests.get") as mock_get:
        mock_get.return_value.text = "<rss><channel><item><title>Mock News</title></item></channel></rss>"
        mock_get.return_value.status_code = 200
        
        worker = SentimentWorker({"token1": "q1"})
    
    # Assert initialized values
    # We won't actually start the process to avoid hanging tests,
    # but we can check initialization
    assert "token1" in worker.markets
    assert worker.market_context == {"token1": "q1"}
    assert worker.process is None
    
    # Start worker
    worker.start()
    assert worker.process is not None
    assert worker.process.is_alive() is True
    
    # Let the worker run its first dummy loop
    score = None
    timeout_start = time.time()
    
    while time.time() < timeout_start + 5:
        if not worker.score_queue.empty():
            score = worker.score_queue.get()
            break
        time.sleep(0.1)
        
    assert score is not None, "Worker did not push anything to queue within timeout"
    assert "token1" in score
    assert isinstance(score["token1"], float)
    
    # Stop the worker cleanly test
    worker.stop()
    assert worker.process.is_alive() is False

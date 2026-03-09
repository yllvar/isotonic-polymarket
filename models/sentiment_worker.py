import multiprocessing as mp
import logging
import time

logger = logging.getLogger(__name__)

class SentimentWorker:
    """
    Runs FinBERT inference in an isolated background process to prevent 
    blocking the main Python async event loop during real-time trading.
    """
    def __init__(self, market_context_dict):
        # Queue to pass the scores back to the main thread securely
        self.score_queue = mp.Queue()
        self.market_context = market_context_dict
        self.markets = list(market_context_dict.keys())
        self.process = None
        self._stop_event = mp.Event()
        
    def _worker_loop(self, queue, stop_event, market_context):
        import requests
        import xml.etree.ElementTree as ET
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        
        # Setup logging inside the worker
        from core.config import setup_logging
        setup_logging()
        
        import bm25s
        
        logger.info("Sentiment worker process started using live RSS VADER analysis with BM25 extraction.")
        analyzer = SentimentIntensityAnalyzer()
        
        while not stop_event.is_set():
            try:
                # Fetch REAL live market sentiment via top crypto news headlines
                headlines = []
                try:
                    res = requests.get("https://cointelegraph.com/rss", timeout=5)
                    root = ET.fromstring(res.text)
                    for item in root.findall(".//item/title"):
                        if item.text:
                            headlines.append(item.text)
                except Exception as e:
                    logger.warning(f"Failed to fetch live RSS feed: {e}")
                    headlines = ["Crypto markets remain neutral and stable."]
                    
                scores = {}
                
                # Setup BM25 on the headlines
                # bm25s requires tokenized lists for corpus
                corpus_tokens = bm25s.tokenize(headlines)
                retriever = bm25s.BM25()
                retriever.index(corpus_tokens)
                
                for token, question in market_context.items():
                    query_tokens = bm25s.tokenize(question)
                    
                    # Search the index
                    results, _ = retriever.retrieve(query_tokens, corpus=headlines, k=3)
                    
                    # BM25s returns a batch of arrays, we want the first query's results
                    # Check shape or extract texts
                    if len(results) > 0 and len(results[0]) > 0:
                        top_texts = [res for res in results[0]]
                        news_text = " ".join(top_texts)
                        # Add descriptive log so user can see it works
                        if "Neutral" not in news_text and len(headlines) > 1:
                            logger.info(f"BM25 Matched! Q: '{question[:40]}...' -> A: '{news_text[:60]}...'")
                    else:
                        news_text = "Neutral"
                        
                    vs = analyzer.polarity_scores(news_text)
                    # compound is -1 to 1. Scale down to algorithmic feature weights (-0.1 to 0.1)
                    scores[token] = vs['compound'] * 0.1 
                
                # Push back to main process
                queue.put(scores)
                logger.debug(f"Sentiment worker updated live BM25-targeted VADER scores.")
                
            except Exception as e:
                logger.error(f"Sentiment VADER/BM25 error: {e}")
                
            # Sleep before next update (news updates slowly, every 5 mins is fine for simulation)
            if stop_event.wait(timeout=300):
                break

    def start(self):
        self.process = mp.Process(
            target=self._worker_loop, 
            args=(self.score_queue, self._stop_event, self.market_context),
            daemon=True
        )
        self.process.start()

    def stop(self):
        if self.process:
            self._stop_event.set()
            self.process.join(timeout=2)

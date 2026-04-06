import multiprocessing as mp
import logging
import time
import requests
import xml.etree.ElementTree as ET
from typing import Dict, List

logger = logging.getLogger(__name__)


class SentimentWorker:
    """
    Runs FinBERT inference in an isolated background process to prevent 
    blocking the main Python async event loop during real-time trading.
    
    News sources:
    - Cointelegraph RSS for crypto news
    - NewsAPI for broader coverage (if available)
    """
    
    def __init__(self, market_context_dict: Dict[str, str]):
        self.score_queue = mp.Queue()
        self.market_context = market_context_dict
        self.markets = list(market_context_dict.keys())
        self.process = None
        self._stop_event = mp.Event()
        
        # News sources
        self.news_sources = {
            'cointelegraph': 'https://cointelegraph.com/rss',
        }
        
    def _fetch_news_cointelegraph(self) -> List[str]:
        """Fetch news from Cointelegraph RSS"""
        headlines = []
        try:
            res = requests.get(self.news_sources['cointelegraph'], timeout=10)
            root = ET.fromstring(res.text)
            for item in root.findall(".//item/title"):
                if item.text:
                    headlines.append(item.text)
            logger.debug(f"Fetched {len(headlines)} headlines from Cointelegraph")
        except Exception as e:
            logger.warning(f"Failed to fetch Cointelegraph RSS: {e}")
        return headlines
    
    def _fetch_news_generic(self) -> List[str]:
        """Fetch generic news as fallback"""
        headlines = []
        try:
            # Try alternative RSS feeds
            feeds = [
                'https://feeds.bbci.co.uk/news/rss.xml',
                'https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml'
            ]
            for feed_url in feeds:
                try:
                    res = requests.get(feed_url, timeout=5)
                    root = ET.fromstring(res.text)
                    for item in root.findall(".//item/title"):
                        if item.text:
                            headlines.append(item.text)
                    if len(headlines) > 10:
                        break
                except:
                    continue
        except Exception as e:
            logger.warning(f"Failed to fetch generic news: {e}")
        return headlines[:50]  # Limit to 50 headlines
    
    def _search_news_for_event(self, query: str, headlines: List[str], top_k: int = 3) -> str:
        """
        Simple keyword-based search to find news relevant to a market question.
        
        Args:
            query: The market question (e.g., "Will BTC hit $100k by 2024?")
            headlines: List of news headlines
            top_k: Number of top matching headlines to return
            
        Returns:
            Combined text of top_k matching headlines
        """
        # Extract key terms from the question
        # Remove common question words
        stopwords = {'will', 'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 
                    'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
                    'will', 'would', 'could', 'should', 'may', 'might', 'must',
                    'shall', 'can', 'need', 'dare', 'ought', 'used', 'to', 'by',
                    'before', 'after', 'on', 'at', 'in', 'for', 'of', 'with',
                    'that', 'this', 'these', 'those', 'it', 'its', 'what', 'which',
                    'who', 'whom', 'whose', 'where', 'when', 'why', 'how'}
        
        # Extract meaningful words
        words = query.lower().split()
        keywords = [w.strip('?.,!') for w in words if w.lower() not in stopwords and len(w) > 2]
        
        # Score each headline by keyword matches
        scored = []
        for headline in headlines:
            headline_lower = headline.lower()
            score = sum(1 for kw in keywords if kw in headline_lower)
            if score > 0:
                scored.append((score, headline))
        
        # Sort by score descending
        scored.sort(reverse=True, key=lambda x: x[0])
        
        # Return top k matched headlines
        if scored:
            top_headlines = [h for _, h in scored[:top_k]]
            result = " ".join(top_headlines)
            logger.info(f"BM25 Matched: Q='{query[:50]}...' -> '{result[:80]}...'")
            return result
        
        return "No relevant news found."
    
    def _worker_loop(self, queue, stop_event, market_context):
        """Main worker loop"""
        # Setup logging
        from core.config import setup_logging
        setup_logging()
        
        # Import FinBERT here (in worker process)
        from models.finbert_sentiment import get_finbert_analyzer
        finbert = get_finbert_analyzer()
        finbert.load()
        logger.info("FinBERT sentiment worker started.")
        
        while not stop_event.is_set():
            try:
                # Fetch news
                headlines = self._fetch_news_cointelegraph()
                if not headlines:
                    headlines = self._fetch_news_generic()
                
                if not headlines:
                    headlines = ["Market sentiment remains neutral."]
                
                scores = {}
                
                # Analyze sentiment for each market
                for token, question in market_context.items():
                    try:
                        # Find relevant news for this specific question
                        relevant_news = self._search_news_for_event(question, headlines, top_k=3)
                        
                        # Analyze with FinBERT
                        sentiment_result = finbert.analyze(relevant_news)
                        
                        # FinBERT returns: positive, negative, neutral, sentiment_score
                        # sentiment_score: -1 (very negative) to +1 (very positive)
                        # Scale to feature range (-0.1 to 0.1)
                        scores[token] = sentiment_result['sentiment_score'] * 0.1
                        
                        logger.debug(
                            f"FinBERT: score={scores[token]:.4f} "
                            f"(pos={sentiment_result['positive']:.2f}, "
                            f"neg={sentiment_result['negative']:.2f}, "
                            f"neu={sentiment_result['neutral']:.2f})"
                        )
                        
                    except Exception as e:
                        logger.warning(f"FinBERT analysis error for {token[:20]}...: {e}")
                        scores[token] = 0.0
                
                # Push scores to main process
                queue.put(scores)
                logger.debug(f"Sentiment worker updated {len(scores)} FinBERT scores.")
                
            except Exception as e:
                logger.error(f"Sentiment worker error: {e}")
            
            # Update every 5 minutes (news doesn't change that fast)
            if stop_event.wait(timeout=300):
                break
    
    def start(self):
        """Start the worker process"""
        self.process = mp.Process(
            target=self._worker_loop, 
            args=(self.score_queue, self._stop_event, self.market_context),
            daemon=True
        )
        self.process.start()
        logger.info("Sentiment worker process started.")
    
    def stop(self):
        """Stop the worker process"""
        if self.process:
            self._stop_event.set()
            self.process.join(timeout=5)
            logger.info("Sentiment worker stopped.")
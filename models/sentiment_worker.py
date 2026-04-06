import multiprocessing as mp
import logging
import time
import requests
import xml.etree.ElementTree as ET
from typing import Dict, List
from rank_bm25 import BM25Okapi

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
        BM25-based search for finding news relevant to a market question.
        
        BM25 is better than keyword counting because it:
        - Accounts for term frequency saturation
        - Normalizes by document length
        - Handles term frequency better
        
        Args:
            query: The market question
            headlines: List of news headlines
            top_k: Number of top matching headlines to return
            
        Returns:
            Combined text of top_k matching headlines
        """
        if not headlines:
            return "No news."
        
        # Preprocess query - handle hyphens
        noise = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                 'could', 'should', 'may', 'might', 'can', 'to', 'of', 'in',
                 'for', 'on', 'at', 'by', 'with', 'that', 'this', 'it', 'its',
                 'says', 'said', 'report', 'reports', 'news', 'update', 'latest'}
        
        query_words = query.lower().replace('?', ' ').replace('.', ' ').replace(',', ' ').split()
        query_tokens = []
        for w in query_words:
            w = w.strip('?!.,;:()[]{}"')
            if '-' in w:
                query_tokens.extend([p for p in w.split('-') if len(p) > 2 and p not in noise])
            elif len(w) > 2 and w not in noise:
                query_tokens.append(w)
        
        if not query_tokens:
            return "No keywords."
        
        # Tokenize headlines
        headline_tokens = []
        for h in headlines:
            words = h.lower().replace('?', ' ').replace('.', ' ').replace(',', ' ').split()
            tokens = []
            for w in words:
                w = w.strip('?!.,;:()[]{}"\'')
                if len(w) > 2 and w not in noise:
                    tokens.append(w)
            headline_tokens.append(tokens)
        
        # Build BM25 index
        corpus = [h.lower() for h in headlines]
        if len(corpus) < 2:
            return headlines[0] if headlines else "No news."
        
        try:
            bm25 = BM25Okapi(headline_tokens)
            scores = bm25.get_scores(query_tokens)
            
            # Get top results
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            
            matched_headlines = [headlines[i] for i in top_indices if scores[i] > 0]
            
            if matched_headlines:
                result = " ".join(matched_headlines)
                logger.info(f"BM25: '{query[:40]}...' -> '{result[:60]}...'")
                return result
        except Exception as e:
            logger.warning(f"BM25 failed: {e}")
        
        return "No match."
    
    def _worker_loop(self, queue, stop_event, market_context):
        """Main worker loop"""
        # Setup logging
        from core.config import setup_logging
        setup_logging()
        
        # Import VADER here (in worker process)
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        logger.info("VADER sentiment worker started with improved event matching.")
        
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
                        
                        # Analyze with VADER
                        vs = analyzer.polarity_scores(relevant_news)
                        
                        # compound is -1 to 1. Scale to feature range (-0.1 to 0.1)
                        scores[token] = vs['compound'] * 0.1
                        
                        logger.debug(
                            f"VADER: score={scores[token]:.4f} "
                            f"(compound={vs['compound']:.2f})"
                        )
                        
                    except Exception as e:
                        logger.warning(f"VADER analysis error for {token[:20]}...: {e}")
                        scores[token] = 0.0
                
                # Push scores to main process
                queue.put(scores)
                logger.debug(f"Sentiment worker updated {len(scores)} VADER scores.")
                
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
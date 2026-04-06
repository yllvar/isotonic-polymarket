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
        Keyword-based search with smart filtering for market-specific news.
        
        Args:
            query: The market question
            headlines: List of news headlines
            top_k: Number of top matching headlines to return
            
        Returns:
            Combined text of top_k matching headlines
        """
        # Minimal noise words
        noise = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'can', 'to', 'of', 'in',
            'for', 'on', 'at', 'by', 'with', 'that', 'this', 'it', 'its',
            'as', 'from', 'or', 'and', 'but', 'not', 'no', 'all', 'each',
            'says', 'said', 'report', 'reports', 'news', 'update', 'latest'
        }
        
        # Extract keywords - handle hyphens and keep short terms
        words = query.lower().replace('?', ' ').replace('.', ' ').replace(',', ' ').split()
        keywords = []
        for w in words:
            w = w.strip('?!.,;:()[]{}"')
            # Handle hyphens: "russia-ukraine" -> ["russia", "ukraine"]
            if '-' in w:
                keywords.extend([part for part in w.split('-') if len(part) > 2 and part not in noise])
            elif len(w) > 2 and w not in noise:
                keywords.append(w)
        
        if len(keywords) < 2:
            return "No keywords."
        
        # Score headlines
        scored = []
        for headline in headlines:
            headline_lower = headline.lower()
            
            # Find matching keywords
            matched = [kw for kw in keywords if kw in headline_lower]
            if len(matched) < 2:
                continue
            
            # Score: number of matches + bonus for rare terms
            score = len(matched)
            score += sum(0.1 for kw in matched if len(kw) > 6)
            
            # Bonus for phrase match
            words_in_head = headline_lower.split()
            for i in range(len(words_in_head) - 1):
                phrase = words_in_head[i] + ' ' + words_in_head[i+1]
                if any(kw in phrase for kw in keywords if len(kw) > 4):
                    score *= 1.5
                    break
            
            scored.append((score, headline))
        
        scored.sort(reverse=True, key=lambda x: x[0])
        
        if scored:
            top = [h for _, h in scored[:top_k]]
            result = " ".join(top)
            logger.info(f"Match: '{query[:40]}...' -> '{result[:60]}...'")
            return result
        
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
import logging
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from scipy.special import softmax
import numpy as np

logger = logging.getLogger(__name__)

class FinBERTSentiment:
    """
    FinBERT sentiment analyzer for financial text.
    Uses ProsusAI/finbert model for financial sentiment analysis.
    """
    def __init__(self):
        self.model_name = "ProsusAI/finbert"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._loaded = False
        self.model = None
        self.tokenizer = None
        
    def load(self):
        """Lazy load the model"""
        if self._loaded:
            return
            
        try:
            logger.info(f"Loading FinBERT model ({self.model_name}) on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            self._loaded = True
            logger.info("FinBERT model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load FinBERT: {e}")
            raise
    
    def analyze(self, text, return_tensor=False):
        """
        Analyze sentiment of a single text.
        
        Args:
            text: Financial text to analyze
            return_tensor: If True, return raw tensor, else return dict
            
        Returns:
            dict with keys: 'positive', 'negative', 'neutral', 'sentiment_score'
            sentiment_score is from -1 (very negative) to +1 (very positive)
        """
        if not self._loaded:
            self.load()
            
        if not text or len(text.strip()) == 0:
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34, 'sentiment_score': 0.0}
        
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    text, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=512,
                    padding=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.model(**inputs)
                logits = outputs.logits.cpu().numpy()[0]
                
                # Apply softmax to get probabilities
                probs = softmax(logits)
                
                # Model output order: ["positive", "negative", "neutral"]
                pos_prob = probs[0]
                neg_prob = probs[1]
                neu_prob = probs[2]
                
                # Calculate sentiment score: weighted average
                # positive contributes +1, negative contributes -1, neutral contributes 0
                sentiment_score = pos_prob - neg_prob
                
                return {
                    'positive': float(pos_prob),
                    'negative': float(neg_prob),
                    'neutral': float(neu_prob),
                    'sentiment_score': float(sentiment_score)
                }
        except Exception as e:
            logger.warning(f"FinBERT analysis failed: {e}")
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34, 'sentiment_score': 0.0}
    
    def batch_analyze(self, texts):
        """
        Analyze sentiment for multiple texts.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of dict results
        """
        if not self._loaded:
            self.load()
            
        results = []
        for text in texts:
            results.append(self.analyze(text))
        return results


def get_finbert_analyzer():
    """Get or create singleton FinBERT analyzer"""
    if not hasattr(get_finbert_analyzer, '_instance'):
        get_finbert_analyzer._instance = FinBERTSentiment()
    return get_finbert_analyzer._instance
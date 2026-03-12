import logging
import numpy as np
from sklearn.exceptions import NotFittedError
from core.config import MAX_KELLY_FRACTION, MIN_SIGNAL_EDGE, MAX_EDGE_BPS

logger = logging.getLogger(__name__)

class PolymarketModel:
    def __init__(self, model):
        self.model = model

    def predict_edge(self, features_dict, market_price, sentiment_score=0.0, is_yes=True):
        """
        Takes the incremental features dict, market price, and optional sentiment 
        score, runs inference, and calculates edge.
        is_yes: True if evaluating the YES token, False for NO token.
        """
        if features_dict is None:
            return None
          
        feature_vector = np.array([[
            features_dict["mid"],
            features_dict["spread"],
            features_dict["momentum_5"],
            features_dict["momentum_20"],
            features_dict["vol_10"],
            features_dict["spread_z"],
            features_dict["mean_revert"],
            features_dict["rsi"],
            sentiment_score
        ]], dtype=np.float32)
        
        try:
            model_prob = self.model.predict_proba(feature_vector)[0, 1]
        except NotFittedError:
            # Fallback if testing with dummy model: default to market price (zero edge)
            model_prob = market_price if is_yes else (1 - market_price)
            
        # Fix: For NO tokens, Prob(NO) = 1 - Prob(Yes)
        effective_prob = model_prob if is_yes else (1 - model_prob)
        edge = effective_prob - market_price
        edge_bps_val = round(edge * 10000, 1)
        
        if 0 < market_price < 1:
            kelly = abs(edge) / (market_price * (1 - market_price))
        else:
            kelly = 0
        kelly = max(0, min(kelly, MAX_KELLY_FRACTION))
        
        # Safety guardrail: clamp extreme edges to NO_TRADE.
        # A degenerate isotonic model can produce near-constant probabilities
        # that create phantom 4000+ bps edges on every market.
        if abs(edge_bps_val) > MAX_EDGE_BPS:
            logger.warning(
                f"Edge sanity check failed: {edge_bps_val:.0f} bps > {MAX_EDGE_BPS:.0f} bps cap. "
                f"model_prob={effective_prob:.4f} market_price={market_price:.4f}. Forcing NO_TRADE."
            )
            return {
                "model_prob": round(effective_prob, 4),
                "market_price": round(market_price, 4),
                "edge_bps": edge_bps_val,
                "signal": "NO_TRADE",
                "kelly_size": 0.0
            }
        
        if edge > MIN_SIGNAL_EDGE:
            signal = "BUY_YES"
        elif edge < -MIN_SIGNAL_EDGE:
            signal = "BUY_NO"
        else:
            signal = "NO_TRADE"
            
        return {
            "model_prob": round(effective_prob, 4),
            "market_price": round(market_price, 4),
            "edge_bps": edge_bps_val,
            "signal": signal,
            "kelly_size": round(kelly, 4)
        }

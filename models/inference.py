import logging
import numpy as np
from sklearn.exceptions import NotFittedError
from core.config import MAX_KELLY_FRACTION, MIN_SIGNAL_EDGE, MAX_EDGE_BPS

logger = logging.getLogger(__name__)

class PolymarketModel:
    def __init__(self, model):
        self.model = model

    def predict_edge(self, features_dict, market_price, sentiment_score=None, is_yes=True):
        """
        Takes the incremental features dict, market price, and optional sentiment 
        score, runs inference, and calculates edge.
        is_yes: True if evaluating the YES token, False for NO token.
        """
        if features_dict is None:
            return None
          
        # Excluding sentiment from model input (weak correlation with targets)
        # Feature order must match train_model.py: ["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "volume_ratio", "volume_momentum_5", "volume_volatility_10", "volume_imbalance", "dollar_volume_momentum_5"]
        # Note: features/incremental.py provides volume_ratio_5 and volume_imbalance (not _30)
        feature_vector = np.array([[
            features_dict["momentum_5"],
            features_dict["momentum_20"],
            features_dict["vol_10"],
            features_dict["spread_z"],
            features_dict["mean_revert"],
            features_dict["rsi"],
            features_dict.get("volume_ratio_5", features_dict.get("volume_ratio_30", features_dict.get("volume_ratio", 1.0))),
            features_dict.get("volume_momentum_5", 0.0),
            features_dict.get("volume_volatility_10", 0.0),
            features_dict.get("volume_imbalance", features_dict.get("volume_imbalance_30", 1.0)),
            features_dict.get("dollar_volume_momentum_5", 0.0)
        ]], dtype=np.float32)
        
        try:
            model_prob = self.model.predict_proba(feature_vector)[0, 1]
        except NotFittedError:
            # Fallback if testing with dummy model: default to 0.5 (random chance)
            model_prob = 0.5
        
        # Model predicts probability of direction (UP/DOWN)
        # Edge is distance from random chance (0.5), not from market price
        # If pred > 0.5 + threshold: BUY_YES (model says UP)
        # If pred < 0.5 - threshold: BUY_NO (model says DOWN)
        effective_prob = model_prob
        edge = abs(effective_prob - 0.5)  # Distance from random
        edge_bps_val = round(edge * 10000, 1)
        
        # Kelly sizing based on edge from 0.5
        kelly = edge * 2  # Simplified Kelly
        kelly = max(0, min(kelly, MAX_KELLY_FRACTION))
        
        # Safety guardrail
        if abs(edge_bps_val) >= MAX_EDGE_BPS:
            logger.warning(
                f"Edge sanity check failed: {edge_bps_val:.0f} bps > {MAX_EDGE_BPS:.0f} bps cap. "
                f"model_prob={effective_prob:.4f}. Forcing NO_TRADE."
            )
            return {
                "model_prob": round(effective_prob, 4),
                "market_price": round(market_price, 4),
                "edge_bps": edge_bps_val,
                "signal": "NO_TRADE",
                "kelly_size": 0.0
            }
        
        # Signal based on prediction direction
        if effective_prob >= 0.5 + MIN_SIGNAL_EDGE:
            signal = "BUY_YES"
        elif effective_prob <= 0.5 - MIN_SIGNAL_EDGE:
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

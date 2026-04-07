import logging
import numpy as np
from sklearn.exceptions import NotFittedError
from core.config import MAX_KELLY_FRACTION, MIN_SIGNAL_EDGE, MAX_EDGE_BPS

logger = logging.getLogger(__name__)

# Hybrid approach: Model trained with sentiment (Option A) + live sentiment boost (Option B)
# This compensates for limited sentiment variance in training data
# NOTE: Weight of 10.0 was causing issues - when sentiment is negative (e.g., -0.0856),
# it would subtract 0.856 from probability, causing negative probabilities!
# Reduced to 0.5 to provide gentle directional influence without overwhelming the model
SENTIMENT_BOOST_WEIGHT = 0.5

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
          
        sentiment_feature = sentiment_score if sentiment_score is not None else 0.0
        
        # Feature order MUST match train_model.py with 17 features:
        # ["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment",
        #  "volume_ratio_30", "volume_momentum_5", "volume_volatility_10", "volume_imbalance_30", "dollar_volume_momentum_5",
        #  "z_score", "price_uncertainty", "convergence_rate", "spread_change", "convergence_magnitude"]
        
        feature_vector = np.array([[
            features_dict["momentum_5"],
            features_dict["momentum_20"],
            features_dict["vol_10"],
            features_dict["spread_z"],
            features_dict["mean_revert"],
            features_dict["rsi"],
            sentiment_feature,
            features_dict.get("volume_ratio_5", features_dict.get("volume_ratio_30", features_dict.get("volume_ratio", 1.0))),
            features_dict.get("volume_momentum_5", 0.0),
            features_dict.get("volume_volatility_10", 0.0),
            features_dict.get("volume_imbalance", features_dict.get("volume_imbalance_30", 1.0)),
            features_dict.get("dollar_volume_momentum_5", 0.0),
            features_dict.get("z_score", 0.0),
            features_dict.get("price_uncertainty", 0.0),
            features_dict.get("convergence_rate", 0.0),
            features_dict.get("spread_change", 0.0),
            features_dict.get("convergence_magnitude", 0.0)
        ]], dtype=np.float32)
        
        logger.debug(
            f"[INFERENCE] Features: m5={features_dict.get('momentum_5', 0):.6f}, m20={features_dict.get('momentum_20', 0):.6f}, "
            f"vol={features_dict.get('vol_10', 0):.6f}, spread_z={features_dict.get('spread_z', 0):.6f}, "
            f"mr={features_dict.get('mean_revert', 0):.6f}, rsi={features_dict.get('rsi', 50):.2f}, "
            f"sent={sentiment_feature:.4f}, "
            f"vr={features_dict.get('volume_ratio_5', features_dict.get('volume_ratio_30', 1.0)):.4f}, "
            f"vm={features_dict.get('volume_momentum_5', 0):.6f}, vv={features_dict.get('volume_volatility_10', 0):.6f}, "
            f"vi={features_dict.get('volume_imbalance', features_dict.get('volume_imbalance_30', 1.0)):.4f}, "
            f"dvm={features_dict.get('dollar_volume_momentum_5', 0):.6f}, "
            f"zs={features_dict.get('z_score', 0):.4f}, pu={features_dict.get('price_uncertainty', 0):.4f}, "
            f"cr={features_dict.get('convergence_rate', 0):.6f}, sc={features_dict.get('spread_change', 0):.6f}, "
            f"cm={features_dict.get('convergence_magnitude', 0):.6f}"
        )
        
        try:
            raw_model_prob = self.model.predict_proba(feature_vector)[0, 1]
            model_prob = raw_model_prob
            logger.debug(f"[INFERENCE] Raw model output: {raw_model_prob:.4f}")
        except NotFittedError:
            model_prob = 0.5
            raw_model_prob = 0.5
        
        # NOTE: Sentiment boost REMOVED because:
        # 1. Sentiment is already a model input feature (index 7)
        # 2. The post-hoc boost was causing negative probabilities when sentiment was negative
        # 3. The model alone should be sufficient for predictions
        # Original code (disabled):
        # if sentiment_score is not None:
        #     sentiment_boost = sentiment_score * SENTIMENT_BOOST_WEIGHT
        #     model_prob = model_prob + sentiment_boost
        
        # Clamp to valid probability range, but respect MAX_EDGE_BPS safety cap
        max_edge = (MAX_EDGE_BPS - 100) / 10000.0
        min_prob = 0.5 - max_edge
        max_prob = 0.5 + max_edge
        
        # Log if clamping is occurring
        if model_prob < min_prob:
            logger.debug(f"[INFERENCE] Probability clamped UP from {model_prob:.4f} to min_prob {min_prob:.4f}")
            model_prob = min_prob
        elif model_prob > max_prob:
            logger.debug(f"[INFERENCE] Probability clamped DOWN from {model_prob:.4f} to max_prob {max_prob:.4f}")
            model_prob = max_prob
        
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

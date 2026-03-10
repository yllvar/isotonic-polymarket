import numpy as np
from sklearn.exceptions import NotFittedError
from core.config import MAX_KELLY_FRACTION, MIN_SIGNAL_EDGE

class PolymarketModel:
    def __init__(self, model):
        self.model = model

    def predict_edge(self, features_dict, market_price, sentiment_score=0.0):
        """
        Takes the incremental features dict, market price, and optional sentiment 
        score, runs inference, and calculates edge.
        """
        if features_dict is None:
            return None
          
        feature_vector = np.array([[
            features_dict["momentum_5"],
            features_dict["momentum_20"],
            features_dict["vol_10"],
            features_dict["spread_z"],
            features_dict["mean_revert"],
            features_dict["rsi"],
            sentiment_score
        ]])
        
        try:
            model_prob = self.model.predict_proba(feature_vector)[0, 1]
        except NotFittedError:
            # Fallback if testing with dummy model
            model_prob = 0.5
            
        edge = model_prob - market_price
        
        if 0 < market_price < 1:
            kelly = abs(edge) / (market_price * (1 - market_price))
        else:
            kelly = 0
        kelly = max(0, min(kelly, MAX_KELLY_FRACTION))
        
        if edge > MIN_SIGNAL_EDGE:
            signal = "BUY_YES"
        elif edge < -MIN_SIGNAL_EDGE:
            signal = "BUY_NO"
        else:
            signal = "NO_TRADE"
            
        return {
            "model_prob": round(model_prob, 4),
            "market_price": round(market_price, 4),
            "edge_bps": round(edge * 10000, 1),
            "signal": signal,
            "kelly_size": round(kelly, 4)
        }

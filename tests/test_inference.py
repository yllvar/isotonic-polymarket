import pytest
import numpy as np
from models.inference import PolymarketModel

class MockModel:
    def __init__(self, fixed_prob=0.5):
        self.fixed_prob = fixed_prob
        
    def predict_proba(self, X):
        return np.array([[1 - self.fixed_prob, self.fixed_prob]])

@pytest.fixture
def base_features():
    return {
        "mid": 0.5,
        "spread": 0.01,
        "momentum_5": 0.0,
        "momentum_20": 0.0,
        "vol_10": 0.0,
        "spread_z": 0.0,
        "mean_revert": 0.0,
        "rsi": 50.0
    }

def test_inference_basic(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.7)) # Increased to clear 0.10 threshold
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    
    assert res is not None
    assert res["model_prob"] == 0.7
    assert res["edge_bps"] == 2000.0  # (0.7 - 0.5) * 10000 = 2000
    assert res["signal"] == "BUY_YES"
    # kelly = edge / (p * (1-p)) = 0.2 / (0.5 * 0.5) = 0.2 / 0.25 = 0.8. Capped at 0.05 (MAX_KELLY_FRACTION).
    assert res["kelly_size"] == 0.05

def test_inference_no_features():
    model = PolymarketModel(MockModel())
    assert model.predict_edge(None, 0.5) is None

def test_inference_buy_no(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.3)) # Prob(YES)=0.3, Price=0.5 -> Edge=-0.2
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "BUY_NO"
    assert res["edge_bps"] == -2000.0

def test_inference_no_trade(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.53)) # Edge=0.03 < MIN_SIGNAL_EDGE threshold
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "NO_TRADE"

def test_kelly_edge_cases(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.8))
    
    # 1. Negative edge properly converts to Kelly fraction up to 0.05 (BUY_NO logic)
    model.model.fixed_prob = 0.2
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["kelly_size"] == 0.05 # edge is -0.3, so kelly is 1.2, capped to 0.05.

    # 2. Market price = 1 (deterministic, div by zero check)
    model.model.fixed_prob = 0.9
    res = model.predict_edge(base_features, market_price=1.0, is_yes=True)
    assert res["kelly_size"] == 0.0
    
    # 3. Market price = 0
    res = model.predict_edge(base_features, market_price=0.0, is_yes=True)
    assert res["kelly_size"] == 0.0

def test_fallback_exception(base_features):
    class ExceptionModel:
        def predict_proba(self, X):
            from sklearn.exceptions import NotFittedError
            raise NotFittedError("Not fitted")
            
    model = PolymarketModel(ExceptionModel())
    # Test fallback for price 0.3
    res = model.predict_edge(base_features, market_price=0.3, is_yes=True)
    # the code falls back to prob=market_price=0.3
    assert res["model_prob"] == 0.3
    assert res["signal"] == "NO_TRADE"
    assert res["edge_bps"] == 0.0

def test_extreme_edge_clamped(base_features):
    """
    Bug 2 regression: extreme model probabilities (edge > 3000 bps)
    must be clamped to NO_TRADE as a safety guardrail.
    
    A model outputting prob=0.98 against market_price=0.48 creates
    edge = 5000 bps, which exceeds the MAX_EDGE_BPS=3000 cap.
    """
    model = PolymarketModel(MockModel(fixed_prob=0.98))
    res = model.predict_edge(base_features, market_price=0.48, is_yes=True)
    
    # The edge_bps should be reported truthfully
    assert abs(res["edge_bps"]) > 3000, (
        f"Expected extreme edge > 3000 bps, got {res['edge_bps']}"
    )
    # But the signal should be forced to NO_TRADE
    assert res["signal"] == "NO_TRADE", (
        f"Extreme edge should be clamped to NO_TRADE, got {res['signal']}"
    )
    # Kelly should be zeroed out for clamped signals
    assert res["kelly_size"] == 0.0

def test_moderate_edge_passes(base_features):
    """
    Edges within the 1000-3000 bps band should still produce valid signals.
    """
    # prob=0.70, market=0.50 => edge=2000 bps (within allowed band)
    model = PolymarketModel(MockModel(fixed_prob=0.70))
    res = model.predict_edge(base_features, market_price=0.50, is_yes=True)
    assert res["signal"] == "BUY_YES"
    assert 1000 < res["edge_bps"] <= 3000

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
    model = PolymarketModel(MockModel(fixed_prob=0.6))
    res = model.predict_edge(base_features, market_price=0.5)
    
    assert res is not None
    assert res["model_prob"] == 0.6
    assert res["edge_bps"] == 1000.0  # (0.6 - 0.5) * 10000 = 1000
    assert res["signal"] == "BUY_YES"
    # kelly = edge / (p * (1-p)) = 0.1 / (0.5 * 0.5) = 0.1 / 0.25 = 0.4. Capped at 0.25.
    assert res["kelly_size"] == 0.25

def test_inference_no_features():
    model = PolymarketModel(MockModel())
    assert model.predict_edge(None, 0.5) is None

def test_inference_buy_no(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.4))
    res = model.predict_edge(base_features, market_price=0.5)
    assert res["signal"] == "BUY_NO"
    assert res["edge_bps"] == -1000.0

def test_inference_no_trade(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.51))
    res = model.predict_edge(base_features, market_price=0.5)
    # Edge is 0.01, which is not > 0.02.
    assert res["signal"] == "NO_TRADE"

def test_kelly_edge_cases(base_features):
    model = PolymarketModel(MockModel(fixed_prob=0.8))
    
    # 1. Negative edge properly converts to Kelly fraction up to 0.25 (BUY_NO logic)
    model.model.fixed_prob = 0.2
    res = model.predict_edge(base_features, market_price=0.5)
    assert res["kelly_size"] == 0.25 # edge is -0.3, so kelly is 1.2, capped to 0.25.

    # 2. Market price = 1 (deterministic, div by zero check)
    model.model.fixed_prob = 0.9
    res = model.predict_edge(base_features, market_price=1.0)
    assert res["kelly_size"] == 0.0
    
    # 3. Market price = 0
    res = model.predict_edge(base_features, market_price=0.0)
    assert res["kelly_size"] == 0.0

def test_fallback_exception(base_features):
    class ExceptionModel:
        def predict_proba(self, X):
            from sklearn.exceptions import NotFittedError
            raise NotFittedError("Not fitted")
            
    model = PolymarketModel(ExceptionModel())
    res = model.predict_edge(base_features, market_price=0.5)
    # the code falls back to prob=0.5
    assert res["model_prob"] == 0.5
    assert res["signal"] == "NO_TRADE"

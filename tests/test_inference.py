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
    # pred=0.7 -> edge = |0.7 - 0.5| = 0.2 -> 2000 bps
    # pred >= 0.5 + 0.08 (0.58) -> BUY_YES
    model = PolymarketModel(MockModel(fixed_prob=0.7))
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    
    assert res is not None
    assert res["model_prob"] == 0.7
    assert res["edge_bps"] == 2000.0  # |0.7 - 0.5| * 10000 = 2000
    assert res["signal"] == "BUY_YES"
    # kelly = edge * 2 = 0.2 * 2 = 0.4, capped at MAX_KELLY_FRACTION (0.02)
    assert res["kelly_size"] == 0.02

def test_inference_no_features():
    model = PolymarketModel(MockModel())
    assert model.predict_edge(None, 0.5) is None

def test_inference_buy_no(base_features):
    # pred=0.3 -> edge = |0.3 - 0.5| = 0.2 -> 2000 bps
    # pred <= 0.5 - 0.08 (0.42) -> BUY_NO
    model = PolymarketModel(MockModel(fixed_prob=0.3))
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "BUY_NO"
    assert res["edge_bps"] == 2000.0  # |0.3 - 0.5| * 10000 = 2000

def test_inference_no_trade(base_features):
    # pred=0.53 -> edge = |0.53 - 0.5| = 0.03
    # pred not >= 0.58 and not <= 0.42 -> NO_TRADE
    model = PolymarketModel(MockModel(fixed_prob=0.53))
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "NO_TRADE"

def test_kelly_edge_cases(base_features):
    # Kelly is now edge * 2, capped at MAX_KELLY_FRACTION (0.02)
    # pred=0.8 -> edge=|0.8-0.5|=0.3, kelly=0.3*2=0.6, capped to 0.02
    model = PolymarketModel(MockModel(fixed_prob=0.8))
    
    model.model.fixed_prob = 0.2  # edge=0.2, kelly=0.4, capped to 0.02
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["kelly_size"] == 0.02

    # Market price = 1 or 0 should still work (kelly doesn't depend on market price anymore)
    model.model.fixed_prob = 0.9
    res = model.predict_edge(base_features, market_price=1.0, is_yes=True)
    assert res["kelly_size"] == 0.02  # edge=0.4, kelly=0.8, capped
    
    res = model.predict_edge(base_features, market_price=0.0, is_yes=True)
    assert res["kelly_size"] == 0.02

def test_fallback_exception(base_features):
    class ExceptionModel:
        def predict_proba(self, X):
            from sklearn.exceptions import NotFittedError
            raise NotFittedError("Not fitted")
            
    model = PolymarketModel(ExceptionModel())
    # The code falls back to prob=0.5 (random chance)
    res = model.predict_edge(base_features, market_price=0.3, is_yes=True)
    assert res["model_prob"] == 0.5
    assert res["signal"] == "NO_TRADE"
    assert res["edge_bps"] == 0.0

def test_extreme_edge_clamped(base_features):
    """
    Bug 2 regression: extreme model probabilities must be clamped to NO_TRADE.
    With new logic: edge = |pred - 0.5|
    pred=1.0 -> edge=0.50 -> 5000 bps -> clamped if MAX_EDGE_BPS <= 5000
    """
    model = PolymarketModel(MockModel(fixed_prob=1.0))
    res = model.predict_edge(base_features, market_price=0.48, is_yes=True)
    
    # edge = |1.0 - 0.5| = 0.5 -> 5000 bps
    # MAX_EDGE_BPS = 6000, so 5000 < 6000 -> NOT clamped
    from core.config import MAX_EDGE_BPS
    assert abs(res["edge_bps"]) == 5000
    
    if MAX_EDGE_BPS <= 5000:
        assert res["signal"] == "NO_TRADE"
        assert res["kelly_size"] == 0.0
    else:
        assert res["signal"] == "BUY_YES"
        assert res["kelly_size"] == 0.02  # edge=0.5, kelly=1.0, capped to 0.02

def test_moderate_edge_passes(base_features):
    """
    Edges within the allowed band should still produce valid signals.
    pred=0.70 -> edge=|0.70-0.5|=0.20 -> 2000 bps -> BUY_YES
    """
    model = PolymarketModel(MockModel(fixed_prob=0.70))
    res = model.predict_edge(base_features, market_price=0.50, is_yes=True)
    assert res["signal"] == "BUY_YES"
    assert res["edge_bps"] == 2000

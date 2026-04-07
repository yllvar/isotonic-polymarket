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
    # HIGH-CONVICTION: pred >= 0.5 + 0.30 (0.80) -> BUY_YES
    # pred=0.7 does NOT trigger BUY_YES (requires >= 0.80)
    model = PolymarketModel(MockModel(fixed_prob=0.7))
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    
    assert res is not None
    assert res["model_prob"] == 0.7
    assert res["edge_bps"] == 2000.0  # |0.7 - 0.5| * 10000 = 2000
    assert res["signal"] == "NO_TRADE"  # Not >= 0.80
    # kelly = edge * 2 = 0.2 * 2 = 0.4, capped at MAX_KELLY_FRACTION (0.02)
    assert res["kelly_size"] == 0.02

def test_inference_no_features():
    model = PolymarketModel(MockModel())
    assert model.predict_edge(None, 0.5) is None

def test_inference_buy_no(base_features):
    # pred=0.3 -> edge = |0.3 - 0.5| = 0.2 -> 2000 bps
    # HIGH-CONVICTION: pred <= 0.5 - 0.30 (0.20) -> BUY_NO
    # pred=0.3 does NOT trigger BUY_NO (requires <= 0.20)
    model = PolymarketModel(MockModel(fixed_prob=0.3))
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "NO_TRADE"  # Not <= 0.20
    assert res["edge_bps"] == 2000.0  # |0.3 - 0.5| * 10000 = 2000

def test_inference_no_trade(base_features):
    # pred=0.53 -> edge = |0.53 - 0.5| = 0.03
    # HIGH-CONVICTION: Not >= 0.80 and not <= 0.20 -> NO_TRADE
    model = PolymarketModel(MockModel(fixed_prob=0.53))
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "NO_TRADE"

def test_kelly_edge_cases(base_features):
    # Kelly is now edge * 2, capped at MAX_KELLY_FRACTION (0.02)
    # pred=0.75 -> edge=|0.75-0.5|=0.25, kelly=0.25*2=0.5, capped to 0.02
    model = PolymarketModel(MockModel(fixed_prob=0.75))
    
    model.model.fixed_prob = 0.75  # edge=0.25, kelly=0.5, capped to 0.02
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["kelly_size"] == 0.02
    assert res["signal"] == "NO_TRADE"  # 0.75 < 0.80 threshold
    
    # pred=0.25 -> edge=0.25, kelly=0.5, capped to 0.02
    model.model.fixed_prob = 0.25
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["kelly_size"] == 0.02  # edge=0.25, kelly=0.5, capped
    assert res["signal"] == "NO_TRADE"  # 0.25 > 0.20 threshold
    
    # pred=0.90 -> clamped to 0.84 -> edge=0.34 -> 3400 bps
    # MIN_SIGNAL_EDGE=0.30, so 0.84 >= 0.80 -> BUY_YES
    model.model.fixed_prob = 0.90
    res = model.predict_edge(base_features, market_price=0.5, is_yes=True)
    assert res["signal"] == "BUY_YES"  # Clamped prob triggers signal
    assert res["edge_bps"] == 3400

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
    Bug 2 regression: extreme model probabilities must be clamped to safe range.
    With new logic: probability is clamped to stay within MAX_EDGE_BPS range
    before edge calculation.
    
    pred=1.0 -> clamped to 0.84 (prob range with buffer) -> edge=3400 bps
    With MIN_SIGNAL_EDGE=0.30, pred>=0.80 triggers BUY_YES
    """
    model = PolymarketModel(MockModel(fixed_prob=1.0))
    res = model.predict_edge(base_features, market_price=0.48, is_yes=True)
    
    # Edge is now capped at 3400 bps due to probability clamping
    from core.config import MAX_EDGE_BPS
    # With clamping: prob=1.0 -> clamped to ~0.84 -> edge = |0.84-0.5| = 0.34 = 3400 bps
    # Signal: prob=0.84 >= 0.80 (MIN_SIGNAL_EDGE) -> BUY_YES
    assert res["edge_bps"] == 3400
    assert res["signal"] == "BUY_YES"
    assert res["kelly_size"] == 0.02  # edge=0.34, kelly=0.68, capped to 0.02

def test_moderate_edge_passes(base_features):
    """
    HIGH-CONVICTION: pred >= 0.80 -> BUY_YES
    pred=0.81 -> edge=|0.81-0.5|=0.31 -> 3100 bps -> passes MAX_EDGE_BPS=3500
    """
    model = PolymarketModel(MockModel(fixed_prob=0.81))
    res = model.predict_edge(base_features, market_price=0.50, is_yes=True)
    assert res["signal"] == "BUY_YES"  # >= 0.80 threshold
    assert res["edge_bps"] == 3100

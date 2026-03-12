import pytest
import time
from unittest.mock import patch
from strategy.isotonic_edge import IsotonicEdgeStrategy
from features.incremental import IncrementalFeatures

def test_features_contract():
    """Verify IncrementalFeatures has all attributes checked by Strategy."""
    engine = IncrementalFeatures("test_token")
    
    # These are the attributes Strategy currently depends on:
    required_attrs = ["last_mid"]
    
    for attr in required_attrs:
        assert hasattr(engine, attr), f"IncrementalFeatures is missing required attribute: {attr}"

@pytest.mark.asyncio
async def test_strategy_heartbeat_init():
    """Verify heartbeat dict is correctly structured."""
    # Mocking dependencies for minimal init
    markets = [{"token_id": "t1"}]
    from unittest.mock import MagicMock
    
    # We need to mock sentiment_queue and model
    with patch("joblib.load", return_value=MagicMock()):
        strategy = IsotonicEdgeStrategy(MagicMock(), markets, MagicMock())
        
        assert "risk_guard" in strategy.loop_heartbeat
        assert "redemption" in strategy.loop_heartbeat
        assert isinstance(strategy.loop_heartbeat["risk_guard"], float)


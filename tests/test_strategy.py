import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock
from strategy.isotonic_edge import IsotonicEdgeStrategy
from data.websocket_client import OrderBook

class MockModel:
    def predict_proba(self, X):
        import numpy as np
        return np.array([[0.2, 0.8]]) # Fixed output probability 0.8 > threshold

class MockOrderManager:
    def __init__(self):
        self.execute_trade_signal = AsyncMock()

class MockQueue:
    def __init__(self, item=None):
        self.item = item
        self._is_empty = False if item else True
        
    def empty(self):
        return self._is_empty
        
    def get_nowait(self):
        if self._is_empty:
            raise Exception("Empty")
        self._is_empty = True
        return self.item

@pytest.mark.asyncio
async def test_strategy_insufficient_data():
    markets_meta = [{"token_id": "token1", "fee_type": "crypto", "is_yes": True}]
    strategy = IsotonicEdgeStrategy(MockModel(), markets_meta, MockQueue())
    strategy.order_manager = MockOrderManager()
    
    ob = OrderBook("token1")
    ob.update(bids=[{"price": "0.45", "size": "1"}], asks=[{"price": "0.55", "size": "1"}])
    
    # Needs 50 ticks to output a valid feature dict. Should return early.
    await strategy.on_market_update("token1", ob)
    strategy.order_manager.execute_trade_signal.assert_not_called()

@pytest.mark.asyncio
async def test_strategy_execution():
    markets_meta = [{"token_id": "token1", "fee_type": "crypto", "is_yes": True}]
    # Provide a mock queue with sentiment update
    queue = MockQueue(item={"token1": 0.05})
    strategy = IsotonicEdgeStrategy(MockModel(), markets_meta, queue)
    strategy.order_manager = MockOrderManager()
    
    ob = OrderBook("token1")
    
    # Push 50 fake ticks to warm up incremental features
    for i in range(50):
        # Fluctuation so we don't get zero std dev
        bid = 0.40 + (i % 5)*0.01 
        ask = 0.60 - (i % 5)*0.01
        ob.update(bids=[{"price": str(bid), "size": "1"}], asks=[{"price": str(ask), "size": "1"}])
        await strategy.on_market_update("token1", ob)
        
    # The last tick should have sufficient data to generate signal (our mock model gives prob 0.8)
    assert strategy.order_manager.execute_trade_signal.call_count >= 1
    assert strategy.current_sentiment["token1"] == 0.05

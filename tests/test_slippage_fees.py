import pytest
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

@pytest.mark.asyncio
async def test_fee_calculation():
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok_crypto", "crypto")
    
    # At p=0.5, C=100
    # fee = 100 * 0.5 * 0.25 * (0.5 * 0.5)^2 = 50 * 0.25 * 0.0625 = 0.78125 -> round 0.7813
    fee = tracker.calculate_fee("tok_crypto", 100, 0.5)
    assert abs(float(fee) - 0.7813) < 0.0001
    
    # Test Sports fee at p=0.5, C=100
    # fee = 100 * 0.5 * 0.0175 * (0.5 * 0.5)^1 = 50 * 0.0175 * 0.25 = 0.21875 -> round 0.2188
    tracker.set_token_fee_config("tok_sports", "sports")
    fee_sports = tracker.calculate_fee("tok_sports", 100, 0.5)
    assert abs(float(fee_sports) - 0.2188) < 0.0001

@pytest.mark.asyncio
async def test_slippage_fill():
    """
    Test the NEW slippage behavior: when orderbook is provided to add_order,
    it calculates slippage and fills immediately with the adjusted price.
    """
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok1", "none")  # No fees for pure slippage test
    
    book = OrderBook("tok1")
    # Depth: 50 @ 0.55, 50 @ 0.58, 150 @ 0.62
    book.asks = {0.55: 50, 0.58: 50, 0.62: 150}
    
    # Place BUY at limit 0.60 WITH orderbook -> fills with slippage
    result = await tracker.add_order("tok1", "BUY", 0.60, 100, orderbook=book)
    
    assert result["status"] == "success"
    # Fills: 50@0.55 + 50@0.58 = 100 shares at avg 0.565
    assert len(tracker.filled_orders) == 1
    fill = tracker.filled_orders[0]
    assert fill["actual_size"] == 100
    assert fill["fill_price"] == 0.565

@pytest.mark.asyncio
async def test_slippage_with_orderbook_param():
    """Test that orderbook parameter in add_order calculates slippage correctly."""
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok1", "none")
    
    book = OrderBook("tok1")
    # Depth: 50 @ 0.55, 50 @ 0.58, 100 @ 0.62
    book.asks = {0.55: 50, 0.58: 50, 0.62: 100}
    
    # BUY at limit 0.60, orderbook provided -> should get slippage
    result = await tracker.add_order("tok1", "BUY", 0.60, 100, orderbook=book)
    
    assert result["status"] == "success"
    # Fill: 50@0.55 + 50@0.58 = avg 0.565
    assert tracker.filled_orders[-1]["fill_price"] == 0.565
    assert tracker.filled_orders[-1]["actual_size"] == 100

@pytest.mark.asyncio
async def test_slippage_without_orderbook():
    """Test backward compatibility: without orderbook, use limit price."""
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok1", "none")
    
    # No orderbook provided -> should use limit price (backward compat)
    result = await tracker.add_order("tok1", "BUY", 0.60, 100)
    
    assert result["status"] == "success"
    assert tracker.filled_orders[-1]["fill_price"] == 0.60

@pytest.mark.asyncio
async def test_partial_fill_with_orderbook():
    """Test partial fill when orderbook has insufficient total liquidity."""
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok1", "none")
    
    book = OrderBook("tok1")
    # Only 20 shares total available at fillable prices (0.55 and 0.58)
    book.asks = {0.55: 10, 0.58: 10, 0.80: 100}
    
    # Order for 100 shares, but only 20 available at limit or better
    result = await tracker.add_order("tok1", "BUY", 0.60, 100, orderbook=book)
    
    assert result["status"] == "success"
    # 10@0.55 + 10@0.58 = 20 shares at avg 0.565
    assert tracker.filled_orders[-1]["actual_size"] == 20
    assert abs(tracker.filled_orders[-1]["fill_price"] - 0.565) < 0.001

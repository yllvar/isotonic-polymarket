import pytest
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

def test_fee_calculation():
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok_crypto", "crypto")
    
    # At p=0.5, C=100
    # fee = 100 * 0.5 * 0.25 * (0.5 * 0.5)^2 = 50 * 0.25 * 0.0625 = 0.78125 -> round 0.7813
    fee = tracker.calculate_fee("tok_crypto", 100, 0.5)
    assert abs(fee - 0.7813) < 0.0001
    
    # Test Sports fee at p=0.5, C=100
    # fee = 100 * 0.5 * 0.0175 * (0.5 * 0.5)^1 = 50 * 0.0175 * 0.25 = 0.21875 -> round 0.2188
    tracker.set_token_fee_config("tok_sports", "sports")
    fee_sports = tracker.calculate_fee("tok_sports", 100, 0.5)
    assert abs(fee_sports - 0.2188) < 0.0001

def test_slippage_fill():
    """
    With IOC semantics: an order fills against all matchable levels in one tick,
    then is removed. The slippage is the weighted average across levels consumed.
    """
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("tok1", "none")  # No fees for pure slippage test
    
    # Place a BUY order at 0.60 for 100 shares
    tracker.add_order("tok1", "BUY", 0.60, 100)
    
    book = OrderBook("tok1")
    # Depth:
    # 50 shares at 0.55
    # 50 shares at 0.58
    # 150 shares at 0.62 (should NOT fill - above limit)
    book.asks = {0.55: 50, 0.58: 50, 0.62: 150}
    
    tracker.process_tick("tok1", book)
    
    # IOC: order fills 100 shares across two levels (50@0.55 + 50@0.58), then is removed
    assert len(tracker.filled_orders) == 1
    assert len(tracker.pending_orders) == 0  # IOC: removed after fill
    
    fill = tracker.filled_orders[0]
    assert fill["actual_size"] == 100
    # Avg fill price: (50*0.55 + 50*0.58) / 100 = 0.565
    assert fill["fill_price"] == 0.565

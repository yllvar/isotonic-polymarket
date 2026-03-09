import pytest
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

def test_fee_calculation():
    tracker = OrderTracker()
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
    tracker = OrderTracker()
    tracker.set_token_fee_config("tok1", "none") # No fees for pure slippage test
    
    # Place a large BUY order at 0.60 for 200 shares
    tracker.add_order("tok1", "BUY", 0.60, 200)
    
    book = OrderBook("tok1")
    # Depth: 
    # 50 shares at 0.55
    # 50 shares at 0.58
    # 150 shares at 0.62 (should NOT fill)
    book.asks = {0.55: 50, 0.58: 50, 0.62: 150}
    
    tracker.process_tick("tok1", book)
    
    # The order should only partial fill or wait?
    # Current implementation in process_tick says: 
    # if (remaining_size < total_size * 0.01) it counts as full.
    # Here remaining_size = 200 - 100 = 100. So it should stay pending.
    assert len(tracker.pending_orders) == 1
    
    # Now add more liquidity at 0.59 and assume previous liquidity was consumed
    del book.asks[0.55]
    del book.asks[0.58]
    book.asks[0.59] = 150
    tracker.process_tick("tok1", book)
    
    assert len(tracker.filled_orders) == 2
    
    fill_1 = tracker.filled_orders[0]
    assert fill_1["actual_size"] == 100
    # Avg for first fill: (50*0.55 + 50*0.58)/100 = 0.565
    assert fill_1["fill_price"] == 0.565
    
    fill_2 = tracker.filled_orders[1]
    assert fill_2["actual_size"] == 100
    assert fill_2["fill_price"] == 0.59

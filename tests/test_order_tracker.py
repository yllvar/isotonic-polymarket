import pytest
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

def test_order_tracker_place_cancel():
    tracker = OrderTracker()
    res = tracker.add_order("tok1", "BUY", 0.5, 10)
    assert res["status"] == "success"
    order_id = res["order_id"]
    
    assert order_id in tracker.pending_orders
    cancel_res = tracker.cancel_order(order_id)
    assert cancel_res["status"] == "success"
    assert order_id not in tracker.pending_orders
    assert len(tracker.canceled_orders) == 1

def test_order_tracker_fill():
    tracker = OrderTracker()
    tracker.add_order("tok1", "BUY", 0.60, 100)
    tracker.add_order("tok1", "SELL", 0.40, 100)
    
    book = OrderBook("tok1")
    # Market ask is 0.65, bid is 0.35 -> no fills
    book.update([{"price": 0.35, "size": 10}], [{"price": 0.65, "size": 10}])
    tracker.process_tick("tok1", book)
    assert len(tracker.pending_orders) == 2
    
    # Market ask moves to 0.58 -> BUY gets filled
    book.update([], [{"price": 0.58, "size": 100}])
    tracker.process_tick("tok1", book)
    assert len(tracker.filled_orders) == 1
    assert tracker.filled_orders[0]["side"] == "BUY"
    assert len(tracker.pending_orders) == 1
    
    # Market bid moves to 0.42 -> SELL gets filled
    book.update([{"price": 0.42, "size": 100}], [])
    tracker.process_tick("tok1", book)
    assert len(tracker.filled_orders) == 2
    assert len(tracker.pending_orders) == 0

import pytest
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

@pytest.mark.asyncio
async def test_order_tracker_place_cancel():
    tracker = OrderTracker(load_state=False)
    res = await tracker.add_order("tok1", "BUY", 0.5, 10)
    assert res["status"] == "success"
    order_id = res["order_id"]
    
    assert order_id in tracker.pending_orders
    cancel_res = await tracker.cancel_order(order_id)
    assert cancel_res["status"] == "success"
    assert order_id not in tracker.pending_orders
    assert len(tracker.canceled_orders) == 1

@pytest.mark.asyncio
async def test_order_tracker_fill():
    tracker = OrderTracker(load_state=False)
    await tracker.add_order("tok1", "BUY", 0.60, 10)
    await tracker.add_order("tok1", "SELL", 0.40, 10)
    
    book = OrderBook("tok1")
    # Market ask is 0.65, bid is 0.35 -> no fills
    book.update([{"price": 0.35, "size": 100}], [{"price": 0.65, "size": 100}])
    await tracker.process_tick("tok1", book)
    assert len(tracker.pending_orders) == 2
    
    # Market ask moves to 0.58 -> BUY gets filled (IOC: fully consumed)
    book.update([], [{"price": 0.58, "size": 100}])
    await tracker.process_tick("tok1", book)
    assert len(tracker.filled_orders) == 1
    assert tracker.filled_orders[0]["side"] == "BUY"
    assert len(tracker.pending_orders) == 1
    
    # Market bid moves to 0.42 -> SELL gets filled
    book.update([{"price": 0.42, "size": 100}], [])
    await tracker.process_tick("tok1", book)
    assert len(tracker.filled_orders) == 2
    assert len(tracker.pending_orders) == 0

@pytest.mark.asyncio
async def test_ioc_no_restacking():
    """
    Bug 1 regression: an order must NOT fill more than once across ticks.
    In IOC semantics, after an order fills (even partially), the remainder
    is cancelled and the order is removed from pending_orders.
    """
    tracker = OrderTracker(load_state=False)
    await tracker.add_order("tok1", "BUY", 0.60, 5)
    
    book = OrderBook("tok1")
    book.update([], [{"price": 0.58, "size": 100}])  # Plenty of ask liquidity
    
    # Call process_tick 3 times against the same unchanged book
    await tracker.process_tick("tok1", book)
    await tracker.process_tick("tok1", book)
    await tracker.process_tick("tok1", book)
    
    # The order should fill EXACTLY once, then be removed
    assert len(tracker.filled_orders) == 1, (
        f"Expected 1 fill, got {len(tracker.filled_orders)}. Order stacking bug!"
    )
    assert len(tracker.pending_orders) == 0, (
        "Order should be removed from pending after first fill (IOC semantics)."
    )

@pytest.mark.asyncio
async def test_ioc_partial_fill_cancels_remainder():
    """
    If an order can only partially fill against the book, the filled
    portion is recorded and the unfilled remainder is cancelled (IOC).
    """
    tracker = OrderTracker(load_state=False)
    await tracker.add_order("tok1", "BUY", 0.60, 100)  # Want 100 shares
    
    book = OrderBook("tok1")
    # Only 30 shares available at a fillable price
    book.update([], [{"price": 0.55, "size": 30}])
    
    await tracker.process_tick("tok1", book)
    
    # Should have 1 fill for 30 shares
    assert len(tracker.filled_orders) == 1
    assert tracker.filled_orders[0]["actual_size"] == 30
    
    # Order should be GONE from pending (remainder cancelled, not persisted)
    assert len(tracker.pending_orders) == 0, (
        "Partial fill should cancel remainder in IOC mode."
    )
    
    # Calling again should produce NO additional fills
    await tracker.process_tick("tok1", book)
    assert len(tracker.filled_orders) == 1

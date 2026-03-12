import pytest
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

def test_hostile_market_flash_crash():
    """
    Simulates a flash crash where liquidity completely vanishes on one side of the book,
    forcing the spread out to infinity or massive percentages.
    """
    tracker = OrderTracker(load_state=False)
    tracker.set_token_fee_config("hostile_token", "crypto")
    
    # 1. Normal Market Conditions
    book = OrderBook("hostile_token")
    book.bids = {0.50: 1000, 0.49: 2000}
    book.asks = {0.52: 1000, 0.53: 2000}
    
    assert abs(book.spread - 0.02) < 0.0001
    
    # Place a limit buy order at 0.51 (Inside the spread)
    tracker.add_order("hostile_token", "BUY", 0.51, 100)
    filled_normal = tracker.process_tick("hostile_token", book)
    assert len(filled_normal) == 0 # Should not fill, best ask is 0.52
    
    # 2. Flash Crash - All Bids Vanish
    book.bids = {} # Liquidity evaporates
    book.asks = {0.52: 1000, 0.53: 2000}
    
    # Spread should be mathematically maxed (0.52 - 0.0) -> 0.52 based on property logic
    assert book.spread == 0.52 # (Best ask is 0.52, fallback bid is 0.0)
    
    # Process tick - OrderTracker must not crash when looping over empty bids
    filled_crash = tracker.process_tick("hostile_token", book)
    assert len(filled_crash) == 0
    
    # 3. Market reverses aggressively - Ask drops to 0.40
    book.asks = {0.40: 50, 0.41: 100} # Our 0.51 limit order is now massively beneficial
    
    # Process - We should get filled at the better market price of 0.40 and 0.41
    filled_recovery = tracker.process_tick("hostile_token", book)
    assert len(filled_recovery) == 1
    
    fill_record = tracker.filled_orders[0]
    assert fill_record["actual_size"] == 100
    
    # First 50 shares fill at 0.40, next 50 fill at 0.41
    expected_price = (50 * 0.40 + 50 * 0.41) / 100
    assert abs(fill_record["fill_price"] - expected_price) < 0.0001
    
    print("Hostile Flash Crash survived perfectly. Order filled securely at improved execution slip.")

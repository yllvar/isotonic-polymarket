import logging
from data.websocket_client import OrderBook

def test_orderbook_apply_update():
    ob = OrderBook("token")
    
    # Apply some bids
    ob.apply_update([{"price": "0.50", "size": "100"}], "bids")
    assert ob.bids[0.50] == 100.0
    
    # Update size
    ob.apply_update([{"price": "0.50", "size": "150"}], "bids")
    assert ob.bids[0.50] == 150.0
    
    # Remove bid (size 0)
    ob.apply_update([{"price": "0.50", "size": "0"}], "bids")
    assert 0.50 not in ob.bids

def test_orderbook_mid_spread():
    ob = OrderBook("token")
    
    # Empty book
    assert ob.mid == 0.5
    assert ob.spread == 1.0
    
    # Only bids
    ob.update(bids=[{"price": "0.40", "size": "100"}], asks=[])
    assert ob.mid == 0.7  # (0.4 + 1.0) / 2
    assert ob.spread == 0.6 # 1.0 - 0.4
    
    # Bids and Asks
    ob.update(bids=[{"price": "0.45", "size": "1"}], asks=[{"price": "0.55", "size": "1"}])
    assert ob.mid == 0.5
    assert round(ob.spread, 2) == 0.1
    
    # Multiple levels, it should pick max bid and min ask
    ob.update(
        bids=[{"price": "0.48", "size": "1"}], 
        asks=[{"price": "0.52", "size": "1"}, {"price": "0.60", "size": "5"}]
    )
    assert ob.mid == 0.5 # (0.48 + 0.52)/2
    assert round(ob.spread, 2) == 0.04

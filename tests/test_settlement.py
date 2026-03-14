import pytest
import asyncio
import os
from decimal import Decimal
from execution.order_tracker import OrderTracker
from data.websocket_client import OrderBook

@pytest.mark.asyncio
async def test_settlement_payout():
    """Verify that handle_settlement correctly pays out winners and clears losers."""
    tracker = OrderTracker(trade_log_path="/tmp/test_settlement.csv", load_state=False)
    tracker.virtual_balance = Decimal("100.0")
    
    token_yes = "tok_yes"
    token_no = "tok_no"
    tracker.set_token_pair(token_yes, token_no)
    
    # 1. Buy some YES
    # Mock book for execution
    book = OrderBook(token_yes)
    book.asks = {0.60: 100}
    
    await tracker.add_order(token_yes, "BUY", 0.60, 10)
    await tracker.process_tick(token_yes, book, current_time=1000)
    
    # Check inventory
    assert tracker.positions[token_yes] == 10
    # Balance = 100 - (10 * 0.60) - fee. 
    # Default fee for crypto is 0.25 rate, exp 2. 
    # p=0.6, prob_factor = 0.6 * 0.4 = 0.24. fee = 10 * 0.6 * 0.25 * (0.24^2) = 6 * 0.25 * 0.0576 = 0.0864.
    # Cost = 6.0864. Balance = 93.9136
    assert tracker.virtual_balance < Decimal("100.0")
    bal_before = tracker.virtual_balance
    
    # 2. Settle YES at 1.0 (WIN)
    await tracker.handle_settlement(token_yes, 1.0, current_time=2000)
    
    # Position should be gone
    assert token_yes not in tracker.positions
    # Balance should increase by 10.0
    assert tracker.virtual_balance == bal_before + Decimal("10.0")
    
    # 3. Repeat for a loss
    await tracker.add_order(token_yes, "BUY", 0.60, 10, current_time=3000)
    await tracker.process_tick(token_yes, book, current_time=3001)
    bal_before_loss = tracker.virtual_balance
    
    await tracker.handle_settlement(token_yes, 0.0, current_time=4000)
    assert token_yes not in tracker.positions
    # Balance should NOT increase
    assert tracker.virtual_balance == bal_before_loss

if __name__ == "__main__":
    pytest.main([__file__])

import pytest
from unittest.mock import patch, MagicMock
from execution.order_manager import OrderManager

@pytest.fixture
def mock_clob():
    with patch("execution.order_manager.ClobClient") as mock:
        instance = mock.return_value
        instance.create_or_derive_api_creds.return_value = {"key": "test_cred"}
        instance.create_and_post_order.return_value = {"orderID": "real_mock_id_456"}
        instance.cancel.return_value = "Success"
        yield instance

@pytest.mark.asyncio
@patch("execution.order_manager.PAPER_TRADE", False)
async def test_order_manager_place_and_cancel(mock_clob):
    om = OrderManager()
    
    # Should use the mocked client
    res = await om.place_order("token1", "BUY", 0.5, 100)
    assert res["status"] == "success"
    assert res["order_id"] == "real_mock_id_456"
    mock_clob.create_and_post_order.assert_called_once()
    
    res2 = await om.cancel_order(res["order_id"])
    assert res2["status"] == "success"
    mock_clob.cancel.assert_called_once_with("real_mock_id_456")

@pytest.mark.asyncio
async def test_order_manager_trade_signal_handling(mock_clob):
    om = OrderManager()
    
    with patch.object(om, "place_order") as mock_place:
        with patch.object(om, "get_usdc_balance", return_value=1000.0) as mock_balance:
            # Case 1: NO_TRADE signal
            edge_result_no_trade = {"signal": "NO_TRADE", "kelly_size": 0.1, "market_price": 0.5}
            await om.execute_trade_signal("token1", edge_result_no_trade)
            mock_place.assert_not_called()
            
            # Case 2: Very small size
            edge_result_small = {"signal": "BUY_YES", "kelly_size": 0.001, "market_price": 0.5}
            await om.execute_trade_signal("token1", edge_result_small)
            mock_place.assert_not_called()
            
            # Case 3: Valid trade (1000 * 0.05 / 0.5 = 100 shares)
            edge_result_valid = {"signal": "BUY_YES", "kelly_size": 0.1, "market_price": 0.5}
            await om.execute_trade_signal("token1", edge_result_valid)
            mock_place.assert_called_once_with("token1", "BUY", 0.5, 100.0)
            mock_place.reset_mock()
            
        # Case 4: Insufficient Balance test
        with patch.object(om, "get_usdc_balance", return_value=0.0):
            await om.execute_trade_signal("token1", edge_result_valid)
            mock_place.assert_not_called()

@pytest.mark.asyncio
async def test_position_limit_enforced():
    """
    Fix 3 regression: BUY orders should be blocked when the current
    position >= MAX_POSITION_SHARES (default 50).
    """
    om = OrderManager()
    # Manually set position to the cap
    om.tracker.positions["tok1"] = 50.0
    
    with patch.object(om, "place_order") as mock_place:
        with patch.object(om, "get_usdc_balance", return_value=1000.0):
            edge_result = {
                "signal": "BUY_YES",
                "kelly_size": 0.05,
                "market_price": 0.5
            }
            await om.execute_trade_signal("tok1", edge_result)
            mock_place.assert_not_called()

@pytest.mark.asyncio
async def test_position_limit_allows_sell():
    """
    Position limit should NOT block SELL orders (closing positions).
    """
    om = OrderManager()
    om.tracker.positions["tok1"] = 50.0
    
    with patch.object(om, "place_order") as mock_place:
        with patch.object(om, "get_usdc_balance", return_value=1000.0):
            edge_result = {
                "signal": "BUY_NO",  # This maps to SELL
                "kelly_size": 0.05,
                "market_price": 0.5
            }
            await om.execute_trade_signal("tok1", edge_result)
            # SELL should NOT be blocked by position limit
            mock_place.assert_called_once()

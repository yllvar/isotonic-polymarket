import pytest
from unittest.mock import MagicMock, patch
from execution.order_manager import OrderManager

@pytest.mark.asyncio
async def test_order_manager_init_live_credentials():
    """Verify that OrderManager uses credentials from .env if present instead of re-deriving."""
    with patch("execution.order_manager.ClobClient") as MockClient, \
         patch("execution.order_manager.PAPER_TRADE", False), \
         patch("execution.order_manager.POLY_API_KEY", "test_key"), \
         patch("execution.order_manager.POLY_API_SECRET", "test_secret"), \
         patch("execution.order_manager.POLY_API_PASSPHRASE", "test_pass"):
        
        om = OrderManager(wallet_address="0x" + "1"*40, private_key="1"*64)
        
        # Verify set_api_creds was called with provided creds
        MockClient.return_value.set_api_creds.assert_called_once()
        # Verify it didn't call create_or_derive_api_creds additionally
        MockClient.return_value.create_or_derive_api_creds.assert_not_called()

@pytest.mark.asyncio
async def test_order_manager_kelly_clamping():
    """Verify strictly capping risk at 0.05 even if model suggests higher."""
    from core.config import MAX_KELLY_FRACTION
    assert MAX_KELLY_FRACTION == 0.05
    
    om = OrderManager()
    om.get_usdc_balance = MagicMock(return_value=asyncio_mock_value(100.0))
    om.place_order = MagicMock(return_value=asyncio_mock_value({"status": "success"}))
    
    # 1. Edge Result suggests 10% kelly
    edge_suggested = {"signal": "BUY_YES", "kelly_size": 0.10, "market_price": 0.50}
    await om.execute_trade_signal("token_1", edge_suggested)
    
    # Assert that it only placed order for 5.0 USDC (5% of 100), not 10.0
    # Size in shares = trade_amt / price -> 5.0 / 0.50 = 10.0 shares
    om.place_order.assert_called_with("token_1", "BUY", 0.50, 10.0)

def asyncio_mock_value(val):
    import asyncio
    f = asyncio.Future()
    f.set_result(val)
    return f

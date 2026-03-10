import pytest
from core.config import WALLET_ADDRESS, PRIVATE_KEY
import re

def test_wallet_address_is_evm_compatible():
    # Polymarket is on Polygon (EVM compatible). 
    # Therefore the wallet address must start with 0x and be 42 characters long.
    if not WALLET_ADDRESS:
        pytest.skip("No wallet address configured")
        
    assert WALLET_ADDRESS.startswith("0x"), "Wallet address must be an EVM address starting with 0x for Polymarket (Polygon network)"
    assert len(WALLET_ADDRESS) == 42, "EVM wallet addresses must be 42 characters long"
    assert re.match(r"^0x[a-fA-F0-9]{40}$", WALLET_ADDRESS), "Wallet address must be valid hex"

def test_private_key_is_evm_compatible():
    if not PRIVATE_KEY:
        pytest.skip("No private key configured")
        
    # Private keys in EVM are 64 character hex strings (sometimes prefixed with 0x)
    pk_test = PRIVATE_KEY
    if pk_test.startswith("0x"):
        pk_test = pk_test[2:]
        
    assert len(pk_test) == 64, "EVM private key must be a 64-character hex string (excluding optional 0x prefix)"
from core.config import WALLET_ADDRESS, PRIVATE_KEY, MAX_KELLY_FRACTION

def test_kelly_fraction_safety():
    # Production-grade safety check from PRODUCTION.md
    assert MAX_KELLY_FRACTION <= 0.05, f"Risk limit exceeded! MAX_KELLY_FRACTION is {MAX_KELLY_FRACTION}, should be <= 0.05"

def test_api_credentials_present():
    # Only relevant if paper trading is disabled
    import os
    if os.getenv("PAPER_TRADE", "True").lower() not in ("true", "1", "yes", "t"):
        from core.config import POLY_API_KEY, POLY_API_SECRET, POLY_API_PASSPHRASE
        assert POLY_API_KEY, "POLY_API_KEY must be configured for live trading"
        assert POLY_API_SECRET, "POLY_API_SECRET must be configured for live trading"
        assert POLY_API_PASSPHRASE, "POLY_API_PASSPHRASE must be configured for live trading"


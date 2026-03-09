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
    assert re.match(r"^[a-fA-F0-9]{64}$", pk_test), "Private key must be valid hex"

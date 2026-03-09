import pytest
import numpy as np
import pandas as pd
from features.incremental import IncrementalFeatures

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def engineer_features(mid_prices: list, spreads: list) -> pd.DataFrame:
    df = pd.DataFrame({"mid": mid_prices, "spread": spreads})
    df["momentum_5"] = df["mid"].pct_change(5)
    df["momentum_20"] = df["mid"].pct_change(20)
    df["vol_10"] = df["mid"].rolling(10).std()
    df["spread_z"] = (df["spread"] - df["spread"].rolling(50).mean()) / df["spread"].rolling(50).std()
    df["mean_revert"] = df["mid"] - df["mid"].rolling(30).mean()
    df["rsi"] = compute_rsi(df["mid"], period=14)
    return df

def test_incremental_matches_pandas():
    np.random.seed(42)  
    test_mids = np.cumsum(np.random.normal(0, 0.01, 100)) + 0.5
    test_spreads = np.abs(np.random.normal(0.01, 0.005, 100))
    
    # Run pandas reference
    df = engineer_features(test_mids, test_spreads)
    pd_row = df.iloc[-1].to_dict()
    
    # Run incremental
    inc = IncrementalFeatures("token")
    inc_row = None
    for m, s in zip(test_mids, test_spreads):
        inc_row = inc.update(m, s)
        
    assert inc_row is not None
        
    for k in pd_row:
        # Check almost equal due to float precision
        if pd.isna(pd_row[k]) and np.isnan(inc_row[k]):
            continue
        assert np.isclose(pd_row[k], inc_row[k]), f"Mismatch on {k}: pandas={pd_row[k]}, incremental={inc_row[k]}"

def test_insufficient_data():
    inc = IncrementalFeatures("token")
    assert inc.update(1.0, 0.05) is None
    # 49 updates
    for _ in range(48):
        assert inc.update(1.0, 0.05) is None
    # 50th update should finally return a dict
    res = inc.update(1.0, 0.05)
    assert res is not None
    assert "rsi" in res

def test_zero_variance():
    inc = IncrementalFeatures("token")
    # Provide exactly the same mid and spread to simulate 0 variance over 50 ticks
    for _ in range(50):
        res = inc.update(0.5, 0.01)
        
    assert res is not None
    # Volatility of a constant array is 0
    assert res["vol_10"] == 0.0
    # Spread Z-score denom is 0, so our code defaults to 0.0
    assert res["spread_z"] == 0.0
    # Mean revert of a constant array is 0
    assert res["mean_revert"] == 0.0

def test_rsi_bounds():
    # Only going up
    inc = IncrementalFeatures("token")
    mid = 0.5
    for _ in range(50):
        mid += 0.01
        res = inc.update(mid, 0.01)
    
    expected_gain = 0.01
    assert res is not None
    assert np.isclose(res["rsi"], 100.0)

    # Only going down
    inc2 = IncrementalFeatures("token")
    mid = 0.5
    for _ in range(50):
        mid -= 0.01
        res2 = inc2.update(mid, 0.01)
        
    assert res2 is not None
    assert np.isclose(res2["rsi"], 0.0)


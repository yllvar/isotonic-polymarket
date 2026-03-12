import pandas as pd
import numpy as np

def run_analysis():
    try:
        df = pd.read_csv("logs/paper_trades.csv")
    except Exception:
        print("No trade log found.")
        return

    # Filter out test artifacts
    df = df[~df['TokenID'].str.contains('tok|hostile', case=False, na=False)]
    
    # Identify unique sessions (starts with balance 100)
    # Actually let's just use the last known state
    if df.empty:
        print("No real trades recorded yet.")
        return
        
    last_row = df.iloc[-1]
    
    # Calculate Inventory
    positions = {}
    for _, row in df.iterrows():
        t = row['TokenID']
        s = row['Side']
        sz = float(row['Size'])
        
        if s in ('BUY', 'MINT'):
            positions[t] = positions.get(t, 0.0) + sz
        elif s in ('SELL', 'UNMINT'):
            positions[t] = positions.get(t, 0.0) - sz
            
    active_positions = {k: v for k, v in positions.items() if abs(v) > 0.01}
    
    print("--- 📊 Paper Trading Review (Last 12h) ---")
    print(f"Operational Balance (USDC): ${last_row['VirtualBalance']:.2f}")
    
    print("\n📦 Active Inventory:")
    if not active_positions:
        print("None (Flat)")
    for token, size in active_positions.items():
        # Truncate long token IDs
        display_id = f"{token[:10]}...{token[-10:]}" if len(str(token)) > 20 else token
        print(f" - {display_id}: {size:.2f} shares")

    # Trade logic stats
    real_activity = df[~df['Side'].isin(['MINT','UNMINT'])]
    print(f"\n📈 Trade Performance:")
    print(f" - Total Real Executions: {len(real_activity)}")
    print(f" - Efficiency: {len(df[df['Side'] == 'UNMINT'])} Collateral Redemptions (Unmints)")
    
    # Check for bias
    buys = len(real_activity[real_activity['Side'] == 'BUY'])
    sells = len(real_activity[real_activity['Side'] == 'SELL'])
    print(f" - Buy/Sell Ratio: {buys}/{sells} ({'Long Bias' if buys > sells else 'Balanced'})")

run_analysis()

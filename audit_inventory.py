import pandas as pd
import sqlite3
import os
import logging

def audit_inventory():
    trades_path = "logs/paper_trades.csv"
    db_path = "data_lake/polymarket.db"
    
    if not os.path.exists(trades_path):
        print("Paper trades log not found.")
        return

    # 1. Load trades
    df = pd.read_csv(trades_path)
    
    if df.empty:
        print("No trades found.")
        return
        
    latest_balance = float(df['VirtualBalance'].iloc[-1])

    
    # 2. Reconstruct Inventory
    inventory = {}
    for _, row in df.iterrows():
        token = str(row['TokenID'])
        size = float(row['Size'])
        side = row['Side']
        if side in ('BUY', 'MINT'):
            inventory[token] = inventory.get(token, 0.0) + size
        else:
            inventory[token] = inventory.get(token, 0.0) - size
            
    # 3. Get latest prices from DB
    mtm_value = 0.0
    conn = sqlite3.connect(db_path)
    
    print("\n--- Portfolio Inventory Audit ---")
    print(f"Cash Balance: ${latest_balance:.2f} USDC")
    
    print("\nToken Inventory Value:")
    print(f"{'TokenID':<20} | {'Size':<10} | {'MidPrice':<10} | {'Value':<10}")
    print("-" * 60)
    
    for token, size in inventory.items():
        if abs(size) < 0.001:
            continue
            
        # Get latest mid_price for this token
        try:
            price_df = pd.read_sql(f"SELECT mid_price FROM l2_snapshots WHERE token_id='{token}' ORDER BY timestamp DESC LIMIT 1", conn)
            if not price_df.empty:
                mid_price = price_df['mid_price'].iloc[0]
            else:
                # Fallback to last fill price from CSV if not in snapshots
                mid_price = df[df['TokenID'] == token]['FillPrice'].iloc[-1]
        except Exception:
            mid_price = 0.0
            
        value = size * mid_price
        mtm_value += value
        
        # Truncate token ID for display
        display_id = (token[:17] + '..') if len(token) > 19 else token
        print(f"{display_id:<20} | {size:<10.2f} | {mid_price:<10.4f} | ${value:<9.2f}")
        
    conn.close()
    
    total_value = latest_balance + mtm_value
    print("-" * 60)
    print(f"Total Inventory Value:  ${mtm_value:.2f}")
    print(f"Total Mark-to-Market:   ${total_value:.2f}")
    print("-" * 60)
    
    if total_value > 100.0:
        print("SUCCESS: Strategy is profitable on an MtM basis. Cash is tied in inventory.")
    else:
        print(f"WARNING: Overall MtM loss of ${100.0 - total_value:.2f}. Consider increasing MIN_SIGNAL_EDGE.")

if __name__ == "__main__":
    audit_inventory()

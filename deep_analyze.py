import pandas as pd
import numpy as np
import os

def check_file(path):
    if os.path.exists(path):
        size = os.path.getsize(path)
        print(f"File: {path}, Size: {size} bytes")
        if size > 100:
            df = pd.read_csv(path)
            print(f"  Rows: {len(df)}")
            return df
    else:
        print(f"File: {path} NOT FOUND")
    return None

print("--- Checking CSV Logs ---")
df_micro = check_file('logs/historical_microstructure.csv')
df_sub = check_file('logs/subgraph_history.csv')
df_trades = check_file('logs/paper_trades.csv')

if df_trades is not None and len(df_trades) > 0:
    print("\n--- Trade Analysis ---")
    df_trades['Timestamp'] = pd.to_datetime(df_trades['Timestamp'], unit='s')
    print(df_trades.describe())
    
    # Calculate daily PnL if possible
    df_trades['Date'] = df_trades['Timestamp'].dt.date
    daily = df_trades.groupby('Date')['VirtualBalance'].last()
    print("\nDaily Ending Balance:")
    print(daily)
else:
    print("\nNo paper trades recorded in the CSV yet.")

# Investigate why signal logic might be failing to trigger fills
print("\n--- Signal Investigation ---")
if df_micro is not None:
    print(f"Microstructure covers: {pd.to_datetime(df_micro['timestamp'].min(), unit='s')} to {pd.to_datetime(df_micro['timestamp'].max(), unit='s')}")
    # Check for instances where model_prob >> market_price or vice versa
    # (Since sentiment is often 0.0 in logs, let's see mid vs sentiment)
    print("Sample features from microstructure:")
    print(df_micro[['mid', 'spread', 'sentiment']].tail())

import pandas as pd
import numpy as np
import os

df = pd.read_csv('logs/paper_trades.csv')
print(f"Total Trades: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Basic analysis
sides = df['Side'].value_counts()
print(f"\nSides distribution:\n{sides}")

# Filter out status as it's not in the CSV columns
# if 'status' in df.columns:
#     print("\nTrade Statuses:")
#     print(df['status'].value_counts())

if 'FillPrice' in df.columns:
    print(f"\nAverage Execution Price: {df['FillPrice'].mean():.4f}")

# VirtualBalance analysis
if 'VirtualBalance' in df.columns:
    start_bal = 1000.0
    end_bal = df['VirtualBalance'].iloc[-1]
    pnl = end_bal - start_bal
    print(f"\nPortfolio Analysis:")
    print(f"Starting balance: ${start_bal:.2f}")
    print(f"Current balance:  ${end_bal:.2f}")
    print(f"Unrealized PnL (USDC change): ${pnl:.2f}")
    print(f"Max Drawdown (USDC): ${start_bal - df['VirtualBalance'].min():.2f}")



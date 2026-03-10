import pandas as pd
import numpy as np
import os

df = pd.read_csv('logs/paper_trades.csv')
print(f"Total Trades: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Basic analysis
sides = df['side'].value_counts()
print(f"\nSides distribution:\n{sides}")

print("\nTrade Statuses:")
print(df['status'].value_counts())

if 'realized_pnl' in df.columns:
    print(f"\nTotal Realized PnL: ${df['realized_pnl'].sum():.2f}")
    
# Let's see some basic summary of execution prices or spreads
if 'price' in df.columns:
    print(f"\nAverage Execution Price: {df['price'].mean():.4f}")

if 'pnl' in df.columns:
    winners = df[df['pnl'] > 0]
    losers = df[df['pnl'] <= 0]
    print(f"\nTotal Realized PnL: ${df['pnl'].sum():.2f}")
    print(f"Win Rate: {len(winners)/len(df)*100:.2f}%")


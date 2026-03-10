import pandas as pd

data = []
with open('logs/paper_trades.csv', 'r') as f:
    for i, line in enumerate(f):
        if i == 0: continue
        parts = line.strip().split(',')
        if len(parts) == 8:
            data.append({
                'timestamp': float(parts[0]),
                'side': parts[3],
                'price': float(parts[4]),
                'size': float(parts[5]),
                'fee': float(parts[6]),
                'balance': float(parts[7]),
            })
        elif len(parts) == 7:
            data.append({
                'timestamp': float(parts[0]),
                'side': parts[3],
                'price': float(parts[4]),
                'size': float(parts[5]),
                'fee': 0.0,
                'balance': float(parts[6]),
            })

if not data:
    print("No trades found.")
    exit(0)

df = pd.DataFrame(data)

print(f"=========== PAPER TRADING REPORT ===========")
print(f"Total Trades Executed: {len(df):,}")
print(f"Total Trading Fees: ${df['fee'].sum():.2f}")
print(f"Peak Virtual Balance: ${df['balance'].max():.2f}")
print(f"Final Virtual Balance: ${df['balance'].iloc[-1]:.2f}")
total_pnl = df['balance'].iloc[-1] - 1000.00
print(f"Total Realized PnL (Net of Fees): ${total_pnl:.2f}")

sides = df['side'].value_counts()
print(f"\nDistribution by Side:")
print(sides.to_string())
print(f"\nAverage Execution Price: ${df['price'].mean():.4f}")
print(f"Average Execution Size: {df['size'].mean():.2f} shares")
print(f"============================================")

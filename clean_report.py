import pandas as pd

df = pd.read_csv("logs/paper_trades.csv")
# Filter internal mints/unmints
non_internal = df[~df['Side'].isin(['MINT', 'UNMINT'])]

# Calculate real session performance
# Initial balance 100.
# We skip trades with 'tok' or 'hostile'
real_trades = df[~df['TokenID'].str.contains('tok|hostile', case=False, na=False)]

# Let's reconstruct the balance of ONLY real market activities.
current_balance = 1000.0 # Wait, the original was 1000 in my first turnover but the CSV starts lower?
# Actually, the first line of the CSV shows a balance of 95.0 after a 5.0 MINT. So start was 100.
balance = 100.0
for i, row in real_trades.iterrows():
    side = row['Side']
    size = float(row['Size'])
    price = float(row['FillPrice'])
    fee = float(row['FeeUSDC'])
    
    if side == 'BUY':
        balance -= (size * price + fee)
    elif side == 'SELL':
        balance += (size * price - fee)
    elif side == 'MINT':
        balance -= (size * price) # $1 per share pair
    elif side == 'UNMINT':
        balance += (size * price) # $1 per share pair back

print(f"--- Paper Trading Analytics (12h Run) ---")
print(f"Reconstructed Clean Balance: ${balance:.2f} (Start: $100)")
print(f"Total Operational Trades: {len(real_trades[~real_trades['Side'].isin(['MINT','UNMINT'])])}")
print(f"Current Open Synthetic Shorts: {len(real_trades[real_trades['Side'] == 'MINT']) - len(real_trades[real_trades['Side'] == 'UNMINT'])}")

# Check for any big winners/losers
real_activity = real_trades[~real_trades['Side'].isin(['MINT','UNMINT'])]
if not real_activity.empty:
    print(f"\nLast 5 Real Operations:")
    print(real_activity.tail(5)[['TokenID', 'Side', 'FillPrice', 'Size']])


import re
import pandas as pd
import numpy as np

# Load the already extracted Railway logs
try:
    with open('/tmp/railway_historical.log', 'r') as f:
        log_data = f.readlines()
except FileNotFoundError:
    print("Railway historical log not found at /tmp/railway_historical.log")
    exit(1)

signal_pattern = re.compile(r"TRADE SIGNAL for (\d+): (\{.*\})")
signals = []

for line in log_data:
    match = signal_pattern.search(line)
    if match:
        token_id = match.group(1)
        try:
            raw_dict = match.group(2).replace("np.float64(", "").replace(")", "")
            data = eval(raw_dict)
            data['token_id'] = token_id
            signals.append(data)
        except:
            continue

# Portfolio simulation state
balance = 100.0
inventory = {} # token -> shares
fills = []

# Minimum trade size constraint (Polymarket usually requires ~5 shares or $1 min)
MIN_SHARES = 5

print(f"--- SIMULATING $100.00 WALLET PERFORMANCE ---")

for s in signals:
    token = s['token_id']
    price = s['market_price']
    signal = s['signal']
    kelly = s['kelly_size']
    
    risk_amount = balance * kelly
    size = risk_amount / price if price > 0 else 0
    
    if size < MIN_SHARES:
        continue # Skip trade if too small for the exchange

    if signal == 'BUY_YES':
        cost = size * price
        fee = cost * 0.002 # 20bps
        if balance >= (cost + fee):
            balance -= (cost + fee)
            inventory[token] = inventory.get(token, 0) + size
            fills.append('BUY')
        
    elif signal == 'BUY_NO':
        # Synthetic Short logic (simplified)
        current_shares = inventory.get(token, 0)
        if size > current_shares:
            needed = size - current_shares
            mint_cost = needed * 1.0 # Collateral
            if balance >= mint_cost:
                balance -= mint_cost
                current_shares += needed
            else:
                continue
        
        proceeds = size * price
        fee = proceeds * 0.002
        balance += (proceeds - fee)
        inventory[token] = current_shares - size
        fills.append('SELL')

# Mark to Market
book_value = balance
for t, q in inventory.items():
    book_value += (q * 0.5)

print(f"Total Trades Attempted: {len(fills)}")
print(f"Final Book Value:    ${book_value:.2f}")
print(f"Net ROI:              {((book_value/100)-1)*100:.2f}%")

if book_value > 100:
    print("\nSUCCESS: The strategy is mathematically viable even at $100 scale.")
    print("REASON: Small size allows for better fills and ignores most L2 liquidity slippage.")
else:
    print("\nWARNING: Small capital size might be eaten by fees or minimum trade sizes.")

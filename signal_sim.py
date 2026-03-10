import re
import json
import pandas as pd

# Regular expression to extract trade signals from the Railway logs
# 2026-03-10 02:10:42,444 [INFO] strategy.isotonic_edge: TRADE SIGNAL for 7546...: {'model_prob': ..., 'market_price': ..., 'edge_bps': ..., 'signal': ..., 'kelly_size': ...}
signal_pattern = re.compile(r"TRADE SIGNAL for (\d+): (\{.*\})")

signals = []

with open('/tmp/railway_historical.log', 'r') as f:
    for line in f:
        match = signal_pattern.search(line)
        if match:
            token_id = match.group(1)
            try:
                # Need to handle the 'np.float64' string sometimes found in the dict logs if not already cleaned
                raw_dict = match.group(2).replace("np.float64(", "").replace(")", "")
                data = eval(raw_dict) # Using eval safely here on our own logs
                data['token_id'] = token_id
                signals.append(data)
            except:
                continue

if not signals:
    print("No signal data found to simulate.")
    exit(0)

# Portfolio simulation state
balance = 1000.0
inventory = {} # token -> shares
locked_balance = 0.0

fills = []

print(f"--- Simulating {len(signals)} Railway Cloud Signals ---")

for s in signals:
    token = s['token_id']
    price = s['market_price']
    signal = s['signal']
    kelly = s['kelly_size']
    
    # Simple FIFO/Immediate Fill simulation for the Signal
    if signal == 'BUY_YES':
        # Buying shares
        risk_amount = (balance - locked_balance) * kelly
        size = risk_amount / price if price > 0 else 0
        if size < 1: continue
        
        cost = size * price
        fee = cost * 0.002 # Conservative 20bps fee estimate
        balance -= (cost + fee)
        inventory[token] = inventory.get(token, 0) + size
        fills.append({'side': 'BUY_YES', 'size': size, 'price': price, 'balance': balance})
        
    elif signal == 'BUY_NO':
        # Selling shares we may or may not have (Synthetic Short)
        risk_amount = (balance - locked_balance) * kelly
        size = risk_amount / price if price > 0 else 0
        if size < 1: continue
        
        # Check current inventory
        current_shares = inventory.get(token, 0)
        
        if size > current_shares:
            # Must MINT some shares at $1.00
            needed = size - current_shares
            mint_cost = needed * 1.0
            if balance >= mint_cost:
                balance -= mint_cost
                current_shares += needed
            else:
                continue # Skip if no liquidity for minting
        
        # Now sell the shares
        proceeds = size * price
        fee = proceeds * 0.002
        balance += (proceeds - fee)
        inventory[token] = current_shares - size
        fills.append({'side': 'BUY_NO', 'size': size, 'price': price, 'balance': balance})

if fills:
    final_val = balance
    for t, q in inventory.items():
        # Marking to market at 0.5 parity for simplification in log trace if no exit price
        final_val += (q * 0.5) 
        
    print(f"Total Simulated Fills: {len(fills)}")
    print(f"Starting Balance: $1000.00")
    print(f"Ending Book Value: ${final_val:.2f}")
    print(f"Net Return over log period: {((final_val/1000)-1)*100:.2f}%")

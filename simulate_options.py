#!/usr/bin/env python3
"""
Trade Simulation: Compare Option A (15% tolerance) vs Option C (BUY only)
"""

# Trade data from Railway logs
trades = [
    # (side, limit_price, mid, best_bid, best_ask, filled, slippage_pct, spread_pct)
    ("BUY", 0.44, 0.435, 0.43, 0.44, True, 1.15, 1.0),
    ("BUY", 0.439, 0.4245, 0.41, 0.439, True, 3.42, 3.0),
    ("BUY", 0.1945, 0.1945, 0.189, 0.20, True, 2.83, 1.0),
    ("BUY", 0.34, 0.34, 0.34, 0.34, True, 0.0, 0.0),
    ("SELL", 0.207, 0.207, 0.20, 0.214, True, 3.38, 3.0),
    ("BUY", 0.24, 0.24, 0.23, 0.25, True, 4.17, 4.0),
    ("BUY", 0.20, 0.20, 0.20, 0.20, True, 0.0, 0.0),
    ("BUY", 0.20, 0.20, 0.20, 0.20, True, 0.0, 0.0),
    ("SELL", 0.20, 0.207, 0.20, 0.214, True, 3.38, 3.0),
    
    # Rejected trades
    ("SELL", 0.305, 0.305, 0.25, 0.36, False, 0, 11.0),  # best_bid=0.25
    ("BUY", 0.2015, 0.2015, 0.189, 0.214, False, 0, 0.2),  # asks at extremes
    ("SELL", 0.285, 0.285, 0.23, 0.34, False, 0, 18.0),  # best_bid=0.23
    ("BUY", 0.172, 0.172, 0.047, 0.297, False, 0, 73.0),  # wide spread
]

TOLERANCE_5 = 0.05
TOLERANCE_15 = 0.15

def would_fill_with_tolerance(trade, tolerance):
    side, limit, mid, best_bid, best_ask, _, _, spread = trade
    
    if side == "BUY":
        worst_price = limit * (1 + tolerance)  # Can pay up to this
        best_fillable = best_ask
    else:  # SELL
        worst_price = limit * (1 - tolerance)  # Must get at least this
        best_fillable = best_bid
    
    return best_fillable <= worst_price

print("=" * 70)
print("TRADE SIMULATION: Option A (15% tolerance) vs Option C (BUY only)")
print("=" * 70)

# Current state (5% tolerance)
print("\n--- CURRENT STATE (5% tolerance) ---")
filled_5 = sum(1 for t in trades if t[5])
print(f"Total trades: {len(trades)}")
print(f"Filled: {filled_5}")
print(f"Rejected: {len(trades) - filled_5}")
print(f"Success rate: {filled_5/len(trades)*100:.1f}%")

# Option A: 15% tolerance
print("\n--- OPTION A: 15% TOLERANCE ---")
filled_15 = 0
rejected_15 = 0
for trade in trades:
    if would_fill_with_tolerance(trade, TOLERANCE_15):
        filled_15 += 1
    else:
        rejected_15 += 1

print(f"Would fill: {filled_15}")
print(f"Would reject: {rejected_15}")
print(f"Success rate: {filled_15/len(trades)*100:.1f}%")

# Calculate additional slippage cost with 15% tolerance
additional_slippage_15 = 0
for trade in trades:
    if trade[5] and would_fill_with_tolerance(trade, TOLERANCE_15):
        side = trade[0]
        limit = trade[1]
        best = trade[4] if side == "BUY" else trade[3]
        slippage = abs(best - limit) / limit * 100
        if slippage > trade[6]:  # Higher than current
            additional_slippage_15 += slippage - trade[6]

print(f"Additional slippage cost: ~{additional_slippage_15:.2f}% per trade")

# Option C: BUY only
print("\n--- OPTION C: BUY ONLY ---")
buy_trades = [t for t in trades if t[0] == "BUY"]
sell_trades = [t for t in trades if t[0] == "SELL"]
buy_filled = sum(1 for t in buy_trades if t[5])
sell_filled = sum(1 for t in sell_trades if t[5])

print(f"BUY trades: {len(buy_trades)}")
print(f"BUY filled: {buy_filled}")
print(f"BUY success: {buy_filled/len(buy_trades)*100:.1f}%")
print(f"SELL trades: {len(sell_trades)}")
print(f"SELL filled: {sell_filled}")
print(f"SELL success: {sell_filled/len(sell_trades)*100:.1f}%")

# What if we only trade BUY?
print(f"\nIf we only trade BUY:")
buy_only_filled = buy_filled
buy_only_total = len(buy_trades)
print(f"Would execute: {buy_only_filled}/{buy_only_total} = {buy_only_filled/buy_only_total*100:.1f}%")
print(f"Lost opportunities: {len(sell_trades)} SELL trades skipped")

# Summary
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"""
Option A (15% tolerance):
  - Fills: {filled_15}/{len(trades)} ({filled_15/len(trades)*100:.1f}%)
  - Risk: Higher slippage costs on all trades
  - Benefit: Captures more opportunities

Option C (BUY only):
  - Fills: {buy_filled}/{len(buy_trades)} ({buy_filled/len(buy_trades)*100:.1f}%) 
  - Risk: Misses SELL opportunities
  - Benefit: No SELL failures, simpler logic

Evidence from data:
  - BUY success: {buy_filled}/{len(buy_trades)} = {buy_filled/len(buy_trades)*100:.0f}%
  - SELL success: {sell_filled}/{len(sell_trades)} = {sell_filled/len(sell_trades)*100:.0f}%
""")

# Check balance impact
print("\n--- BALANCE IMPACT (from actual logs) ---")
print(f"Starting balance: $100.00")
print(f"Current balance: $97.73")
print(f"Loss: $2.27 (-2.27%)")
print(f"Trading period: ~1 hour")

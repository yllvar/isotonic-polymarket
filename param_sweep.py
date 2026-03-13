"""
Parameter Sweep: Find optimal trading parameters
"""

import sqlite3
import pandas as pd
import numpy as np
import joblib

def run_sim(df, model, params):
    INITIAL_CAPITAL = 100.0
    MIN_EDGE = params['MIN_EDGE']
    MAX_POSITION_PER_TOKEN = params['MAX_POS']
    MAX_TOTAL_POSITIONS = params['MAX_TOKENS']
    TAKE_PROFIT_PCT = params['TP']
    STOP_LOSS_PCT = params['SL']
    
    positions = {}
    capital = INITIAL_CAPITAL
    trades = []
    
    timestamps = sorted(df['timestamp'].unique())
    
    for ts in timestamps:
        current_data = df[df['timestamp'] == ts]
        
        # Check exits
        tokens_to_remove = []
        for token, pos in positions.items():
            token_data = current_data[current_data['token_id'] == token]
            if len(token_data) == 0:
                continue
                
            mid = token_data['mid_price'].iloc[0]
            
            if pos['side'] == 'BUY_YES':
                pnl_pct = (mid - pos['entry_price']) / pos['entry_price']
            else:
                pnl_pct = (pos['entry_price'] - mid) / pos['entry_price']
            
            if pnl_pct >= TAKE_PROFIT_PCT or pnl_pct <= STOP_LOSS_PCT:
                if pos['side'] == 'BUY_YES':
                    pnl = pos['size'] * (mid - pos['entry_price'])
                else:
                    pnl = pos['size'] * (pos['entry_price'] - mid)
                
                capital += pos['size'] + pnl
                trades.append({'pnl': pnl})
                tokens_to_remove.append(token)
        
        for token in tokens_to_remove:
            del positions[token]
        
        # Check entries
        if len(positions) < MAX_TOTAL_POSITIONS:
            for _, row in current_data.iterrows():
                if len(positions) >= MAX_TOTAL_POSITIONS:
                    break
                token = row['token_id']
                if token in positions:
                    continue
                
                pred = row['pred_prob']
                
                # New signal logic: pred >= 0.5 + threshold -> BUY_YES
                if pred >= 0.5 + MIN_EDGE:
                    size = min(MAX_POSITION_PER_TOKEN, capital / (MAX_TOTAL_POSITIONS - len(positions)))
                    positions[token] = {'entry_price': row['mid_price'], 'size': size, 'side': 'BUY_YES'}
                    capital -= size
                elif pred <= 0.5 - MIN_EDGE:
                    size = min(MAX_POSITION_PER_TOKEN, capital / (MAX_TOTAL_POSITIONS - len(positions)))
                    positions[token] = {'entry_price': row['mid_price'], 'size': size, 'side': 'BUY_NO'}
                    capital -= size
    
    # Close remaining
    final_prices = df.groupby('token_id')['mid_price'].last()
    for token, pos in positions.items():
        if token in final_prices:
            final_price = final_prices[token]
            if pos['side'] == 'BUY_YES':
                pnl = pos['size'] * (final_price - pos['entry_price'])
            else:
                pnl = pos['size'] * (pos['entry_price'] - final_price)
            capital += pos['size'] + pnl
            trades.append({'pnl': pnl})
    
    total_return = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    win_rate = sum(1 for t in trades if t['pnl'] > 0) / len(trades) * 100 if trades else 0
    
    return {
        'return': total_return,
        'trades': len(trades),
        'win_rate': win_rate,
        'final_capital': capital
    }

# Load data once
print('Loading data...')
model = joblib.load('live_model.pkl')

conn = sqlite3.connect('data_lake/polymarket.db')
latest = conn.execute('SELECT MAX(timestamp) FROM l2_snapshots').fetchone()[0]
three_days_ago = latest - (3 * 24 * 3600)

df = pd.read_sql(f'''
    SELECT timestamp, token_id, mid_price, spread
    FROM l2_snapshots
    WHERE timestamp > {three_days_ago}
    ORDER BY timestamp, token_id
''', conn)
conn.close()

df['mid_price'] = pd.to_numeric(df['mid_price'], errors='coerce')
df['spread'] = pd.to_numeric(df['spread'], errors='coerce')
df = df.dropna()
df = df.sort_values(['token_id', 'timestamp']).reset_index(drop=True)

for token in df['token_id'].unique():
    mask = df['token_id'] == token
    token_data = df[mask]['mid_price']
    df.loc[mask, 'momentum_5'] = token_data.pct_change(5)
    df.loc[mask, 'momentum_20'] = token_data.pct_change(20)
    df.loc[mask, 'vol_10'] = token_data.rolling(10).std()
    spread_data = df[mask]['spread']
    df.loc[mask, 'spread_z'] = (spread_data - spread_data.rolling(50).mean()) / spread_data.rolling(50).std()
    df.loc[mask, 'mean_revert'] = (token_data - token_data.rolling(50).mean()) / token_data.rolling(50).std()
    returns = token_data.pct_change()
    gain = returns.where(returns > 0, 0).rolling(14).mean()
    loss = (-returns.where(returns < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, 0.0001)
    df.loc[mask, 'rsi'] = 100 - (100 / (1 + rs))

df['volume_ratio_30'] = 1.0
df['volume_momentum_5'] = 0.0
df['volume_volatility_10'] = 0.0
df['volume_imbalance_30'] = 1.0
df['dollar_volume_momentum_5'] = 0.0
df['future_60'] = df.groupby('token_id')['mid_price'].shift(-60)
df['target'] = (df['future_60'] > df['mid_price']).astype(int)
df = df.dropna()

for col in ['momentum_5', 'momentum_20', 'vol_10', 'spread_z', 'mean_revert', 'rsi']:
    df[col] = df[col].clip(-100, 100)

feature_cols = ['momentum_5', 'momentum_20', 'vol_10', 'spread_z', 'mean_revert', 'rsi', 
                'volume_ratio_30', 'volume_momentum_5', 'volume_volatility_10', 
                'volume_imbalance_30', 'dollar_volume_momentum_5']

X = df[feature_cols].fillna(0).values.astype(np.float32)
probs = model.predict_proba(X)[:, 1]
# New edge logic: |pred - 0.5| (distance from random)
df['pred_prob'] = probs
df['edge'] = abs(df['pred_prob'] - 0.5)

print(f'Data ready: {len(df)} rows')

# Test different parameters
print('\n=== PARAMETER SWEEP ===')
print(f'{"MIN_EDGE":>10} {"MAX_POS":>10} {"MAX_TOK":>10} {"TP":>10} {"SL":>10} {"Return":>10} {"Trades":>10} {"Win%":>10}')
print('-' * 80)

best_result = None
best_return = -999

for MIN_EDGE in [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]:
    for MAX_POS in [2, 5, 10]:
        for MAX_TOKENS in [5, 10, 20]:
            for TP in [0.10, 0.15, 0.20, 0.30]:
                for SL in [-0.10, -0.15, -0.20]:
                    params = {
                        'MIN_EDGE': MIN_EDGE,
                        'MAX_POS': MAX_POS,
                        'MAX_TOKENS': MAX_TOKENS,
                        'TP': TP,
                        'SL': SL
                    }
                    
                    result = run_sim(df, model, params)
                    
                    if result['trades'] >= 10:  # Only consider if we have enough trades
                        print(f'{MIN_EDGE:>10.2f} {MAX_POS:>10.1f} {MAX_TOKENS:>10d} {TP:>10.2f} {SL:>10.2f} {result["return"]:>10.1f}% {result["trades"]:>10d} {result["win_rate"]:>10.1f}%')
                        
                        if result['return'] > best_return:
                            best_return = result['return']
                            best_result = (params, result)

print('\n=== BEST PARAMETERS ===')
if best_result:
    params, result = best_result
    print(f'MIN_EDGE: {params["MIN_EDGE"]}')
    print(f'MAX_POSITION: {params["MAX_POS"]}')
    print(f'MAX_TOKENS: {params["MAX_TOKENS"]}')
    print(f'TAKE_PROFIT: {params["TP"]}')
    print(f'STOP_LOSS: {params["SL"]}')
    print(f'\nReturn: {result["return"]:.2f}%')
    print(f'Trades: {result["trades"]}')
    print(f'Win Rate: {result["win_rate"]:.1f}%')

"""
Simulation: Directional Model Trading with Multiple Tokens
Verifies if the model is profitable when properly closing positions
"""

import sqlite3
import pandas as pd
import numpy as np
import joblib
from collections import defaultdict

def run_simulation():
    print('='*70)
    print('SIMULATION: Multi-Token Directional Trading')
    print('='*70)
    
    # Load model
    model = joblib.load('live_model.pkl')
    
    # Load data - last 3 days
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
    
    print(f'Loaded {len(df)} snapshots, {df["token_id"].nunique()} tokens')
    
    # Simple feature engineering per token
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
    
    # Future target
    df['future_60'] = df.groupby('token_id')['mid_price'].shift(-60)
    df['target'] = (df['future_60'] > df['mid_price']).astype(int)
    
    df = df.dropna()
    
    for col in ['momentum_5', 'momentum_20', 'vol_10', 'spread_z', 'mean_revert', 'rsi']:
        df[col] = df[col].clip(-100, 100)
    
    # Get predictions
    feature_cols = ['momentum_5', 'momentum_20', 'vol_10', 'spread_z', 'mean_revert', 'rsi', 
                    'volume_ratio_30', 'volume_momentum_5', 'volume_volatility_10', 
                    'volume_imbalance_30', 'dollar_volume_momentum_5']
    
    X = df[feature_cols].fillna(0).values.astype(np.float32)
    probs = model.predict_proba(X)[:, 1]
    
    # New edge logic: |pred - 0.5| (distance from random)
    df['pred_prob'] = probs
    df['edge'] = abs(df['pred_prob'] - 0.5)
    
    print(f'Target distribution: {df["target"].mean():.3f}')
    print(f'Prediction mean: {df["pred_prob"].mean():.3f}')
    
    # ==================== SIMULATION ====================
    print('\n' + '='*70)
    print('RUNNING SIMULATION')
    print('='*70)
    
    # Parameters - test different thresholds (now based on pred vs 0.5)
    INITIAL_CAPITAL = 100.0
    MIN_EDGE = 0.08  # 8% from 0.5 (evidence-based optimal)
    MAX_POSITION_PER_TOKEN = 5.0  # Max $5 per token
    MAX_TOTAL_POSITIONS = 10  # Max 10 open positions
    TAKE_PROFIT_PCT = 0.20  # 20% gain
    STOP_LOSS_PCT = -0.15  # -15% loss
    
    # State - track positions per token
    positions = {}  # token -> {'entry_price': float, 'size': float, 'side': str, 'entry_time': float}
    capital = INITIAL_CAPITAL
    trades = []
    
    # Process by time step
    timestamps = sorted(df['timestamp'].unique())
    
    for i, ts in enumerate(timestamps):
        current_data = df[df['timestamp'] == ts]
        
        # Check exits for existing positions
        tokens_to_remove = []
        for token, pos in positions.items():
            token_data = current_data[current_data['token_id'] == token]
            if len(token_data) == 0:
                continue
                
            mid = token_data['mid_price'].iloc[0]
            entry_price = pos['entry_price']
            side = pos['side']
            size = pos['size']
            
            # Calculate PnL %
            if side == 'BUY_YES':
                pnl_pct = (mid - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - mid) / entry_price
            
            # Exit conditions
            if pnl_pct >= TAKE_PROFIT_PCT or pnl_pct <= STOP_LOSS_PCT:
                # Calculate PnL
                if side == 'BUY_YES':
                    pnl = size * (mid - entry_price)
                else:
                    pnl = size * (entry_price - mid)
                
                capital += size + pnl
                trades.append({
                    'token': token,
                    'side': side,
                    'entry_price': entry_price,
                    'exit_price': mid,
                    'size': size,
                    'pnl': pnl,
                    'pnl_pct': pnl_pct,
                    'exit_reason': 'TAKE_PROFIT' if pnl_pct >= 0 else 'STOP_LOSS'
                })
                tokens_to_remove.append(token)
        
        for token in tokens_to_remove:
            del positions[token]
        
        # Check entries if we have room for more positions
        if len(positions) < MAX_TOTAL_POSITIONS:
            for _, row in current_data.iterrows():
                token = row['token_id']
                if token in positions:
                    continue  # Already have position
                
                pred = row['pred_prob']
                edge = row['edge']
                
                # New signal logic: pred >= 0.5 + threshold -> BUY_YES
                if pred >= 0.5 + MIN_EDGE and len(positions) < MAX_TOTAL_POSITIONS:
                    # BUY_YES signal
                    size = min(MAX_POSITION_PER_TOKEN, capital / (MAX_TOTAL_POSITIONS - len(positions)))
                    positions[token] = {
                        'entry_price': row['mid_price'],
                        'size': size,
                        'side': 'BUY_YES',
                        'entry_time': ts
                    }
                    capital -= size
                    
                elif pred <= 0.5 - MIN_EDGE and len(positions) < MAX_TOTAL_POSITIONS:
                    # BUY_NO signal  
                    size = min(MAX_POSITION_PER_TOKEN, capital / (MAX_TOTAL_POSITIONS - len(positions)))
                    positions[token] = {
                        'entry_price': row['mid_price'],
                        'size': size,
                        'side': 'BUY_NO',
                        'entry_time': ts
                    }
                    capital -= size
    
    # Close remaining positions at final price
    final_prices = df.groupby('token_id')['mid_price'].last()
    for token, pos in positions.items():
        if token in final_prices:
            final_price = final_prices[token]
            if pos['side'] == 'BUY_YES':
                pnl = pos['size'] * (final_price - pos['entry_price'])
            else:
                pnl = pos['size'] * (pos['entry_price'] - final_price)
            capital += pos['size'] + pnl
            trades.append({
                'token': token,
                'side': pos['side'],
                'entry_price': pos['entry_price'],
                'exit_price': final_price,
                'size': pos['size'],
                'pnl': pnl,
                'pnl_pct': pnl / pos['size'],
                'exit_reason': 'END_OF_DATA'
            })
    
    # ==================== RESULTS ====================
    print('\n' + '='*70)
    print('SIMULATION RESULTS')
    print('='*70)
    
    print(f'\nInitial Capital: ${INITIAL_CAPITAL:.2f}')
    print(f'Final Capital: ${capital:.2f}')
    print(f'Total Return: {(capital/INITIAL_CAPITAL - 1)*100:.2f}%')
    print(f'Total Trades: {len(trades)}')
    print(f'Final Open Positions: {len(positions)}')
    
    if trades:
        trades_df = pd.DataFrame(trades)
        
        print(f'\n--- TRADE STATISTICS ---')
        print(f'Win Rate: {(trades_df["pnl"] > 0).mean()*100:.1f}%')
        print(f'Average PnL: ${trades_df["pnl"].mean():.2f}')
        print(f'Profit Factor: ${trades_df[trades_df["pnl"] > 0]["pnl"].sum() / abs(trades_df[trades_df["pnl"] < 0]["pnl"].sum()):.2f}' if (trades_df["pnl"] < 0).any() else 'N/A')
        
        # By side
        for side in ['BUY_YES', 'BUY_NO']:
            side_trades = trades_df[trades_df['side'] == side]
            if len(side_trades) > 0:
                wins = (side_trades['pnl'] > 0).sum()
                avg_pnl = side_trades['pnl'].mean()
                print(f'\n{side}:')
                print(f'  Trades: {len(side_trades)}')
                print(f'  Win Rate: {wins/len(side_trades)*100:.1f}%')
                print(f'  Total PnL: ${side_trades["pnl"].sum():.2f}')
        
        # By exit reason
        print(f'\n--- EXIT REASONS ---')
        print(trades_df['exit_reason'].value_counts())
    
    return capital, trades

if __name__ == '__main__':
    run_simulation()

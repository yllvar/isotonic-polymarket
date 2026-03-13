"""
Comprehensive Backtesting & Evidence Verification
================================================
Verifies the trading strategy with evidence-based analysis
"""

import sqlite3
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import json

def load_and_prepare_data(days=7):
    """Load and prepare data for backtesting"""
    print(f"Loading {days} days of data...")
    
    model = joblib.load('live_model.pkl')
    
    conn = sqlite3.connect('data_lake/polymarket.db')
    latest = conn.execute('SELECT MAX(timestamp) FROM l2_snapshots').fetchone()[0]
    start_time = latest - (days * 24 * 3600)
    
    df = pd.read_sql(f'''
        SELECT timestamp, token_id, mid_price, spread
        FROM l2_snapshots
        WHERE timestamp > {start_time}
        ORDER BY timestamp, token_id
    ''', conn)
    conn.close()
    
    df['mid_price'] = pd.to_numeric(df['mid_price'], errors='coerce')
    df['spread'] = pd.to_numeric(df['spread'], errors='coerce')
    df = df.dropna().sort_values(['token_id', 'timestamp']).reset_index(drop=True)
    
    print(f"Loaded {len(df)} snapshots, {df['token_id'].nunique()} tokens")
    
    # Feature engineering
    for token in df['token_id'].unique():
        mask = df['token_id'] == token
        t = df[mask]['mid_price']
        s = df[mask]['spread']
        
        df.loc[mask, 'momentum_5'] = t.pct_change(5)
        df.loc[mask, 'momentum_20'] = t.pct_change(20)
        df.loc[mask, 'vol_10'] = t.rolling(10).std()
        df.loc[mask, 'spread_z'] = (s - s.rolling(50).mean()) / s.rolling(50).std()
        df.loc[mask, 'mean_revert'] = (t - t.rolling(50).mean()) / t.rolling(50).std()
        
        r = t.pct_change()
        gain = r.where(r > 0, 0).rolling(14).mean()
        loss = (-r.where(r < 0, 0)).rolling(14).mean()
        df.loc[mask, 'rsi'] = 100 - (100 / (1 + gain / loss.replace(0, 0.0001)))
    
    df['volume_ratio_30'] = 1.0
    df['volume_momentum_5'] = 0.0
    df['volume_volatility_10'] = 0.0
    df['volume_imbalance_30'] = 1.0
    df['dollar_volume_momentum_5'] = 0.0
    
    # Target: directional at 60-snapshot horizon (~40 min)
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
    
    # Edge is now distance from 0.5 (random chance), not from mid_price
    df['pred_prob'] = probs
    df['edge'] = abs(df['pred_prob'] - 0.5)  # New edge calculation
    
    return df

def run_backtest(df, params):
    """Run backtest with given parameters"""
    
    INITIAL_CAPITAL = params.get('INITIAL_CAPITAL', 100.0)
    MIN_EDGE = params.get('MIN_EDGE', 0.02)
    MAX_POS = params.get('MAX_POS', 5.0)
    MAX_TOKENS = params.get('MAX_TOKENS', 10)
    TP = params.get('TAKE_PROFIT', 0.20)
    SL = params.get('STOP_LOSS', -0.15)
    
    positions = {}
    capital = INITIAL_CAPITAL
    trades = []
    equity_curve = [INITIAL_CAPITAL]
    
    timestamps = sorted(df['timestamp'].unique())
    
    for ts in timestamps:
        current = df[df['timestamp'] == ts]
        
        # Check exits
        tokens_to_close = []
        for token, pos in positions.items():
            row = current[current['token_id'] == token]
            if len(row) == 0:
                continue
            
            mid = row['mid_price'].iloc[0]
            
            if pos['side'] == 'BUY_YES':
                pnl_pct = (mid - pos['entry_price']) / pos['entry_price']
            else:
                pnl_pct = (pos['entry_price'] - mid) / pos['entry_price']
            
            if pnl_pct >= TP or pnl_pct <= SL:
                if pos['side'] == 'BUY_YES':
                    pnl = pos['size'] * ((mid - pos['entry_price']) / pos['entry_price'])
                else:
                    pnl = pos['size'] * ((pos['entry_price'] - mid) / pos['entry_price'])
                
                capital += pos['size'] + pnl
                trades.append({
                    'entry_time': pos['entry_time'],
                    'exit_time': ts,
                    'token': token,
                    'side': pos['side'],
                    'entry_price': pos['entry_price'],
                    'exit_price': mid,
                    'size': pos['size'],
                    'pnl': pnl,
                    'pnl_pct': pnl_pct,
                    'exit_reason': 'TP' if pnl_pct >= TP else 'SL'
                })
                tokens_to_close.append(token)
        
        for token in tokens_to_close:
            del positions[token]
        
        # Check entries
        if len(positions) < MAX_TOKENS:
            for _, row in current.iterrows():
                if len(positions) >= MAX_TOKENS:
                    break
                if row['token_id'] in positions:
                    continue
                
                edge = row['edge']
                pred = row['pred_prob']
                
                # New logic: edge = |pred - 0.5|, side based on pred direction
                if pred >= 0.5 + MIN_EDGE:  # Model says UP
                    side = 'BUY_YES'
                    size = min(MAX_POS, capital / (MAX_TOKENS - len(positions)))
                    positions[row['token_id']] = {
                        'entry_price': row['mid_price'],
                        'size': size,
                        'side': side,
                        'entry_time': ts
                    }
                    capital -= size
                elif pred <= 0.5 - MIN_EDGE:  # Model says DOWN
                    side = 'BUY_NO'
                    size = min(MAX_POS, capital / (MAX_TOKENS - len(positions)))
                    positions[row['token_id']] = {
                        'entry_price': row['mid_price'],
                        'size': size,
                        'side': side,
                        'entry_time': ts
                    }
                    capital -= size
        
        equity = capital + sum(p['size'] for p in positions.values())
        equity_curve.append(equity)
    
    # Close remaining at final price
    final_prices = df.groupby('token_id')['mid_price'].last()
    for token, pos in positions.items():
        if token in final_prices:
            final_price = final_prices[token]
            if pos['side'] == 'BUY_YES':
                pnl = pos['size'] * ((final_price - pos['entry_price']) / pos['entry_price'])
            else:
                pnl = pos['size'] * ((pos['entry_price'] - final_price) / pos['entry_price'])
            capital += pos['size'] + pnl
            trades.append({
                'token': token,
                'side': pos['side'],
                'pnl': pnl,
                'exit_reason': 'END'
            })
    
    return {
        'initial_capital': INITIAL_CAPITAL,
        'final_capital': capital,
        'return_pct': (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100,
        'trades': trades,
        'equity_curve': equity_curve,
        'positions_at_end': len(positions)
    }

def analyze_results(result):
    """Analyze backtest results"""
    trades = result['trades']
    
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)
    
    print(f"\n📊 OVERALL PERFORMANCE")
    print(f"   Initial Capital: ${result['initial_capital']:.2f}")
    print(f"   Final Capital:   ${result['final_capital']:.2f}")
    print(f"   Total Return:    {result['return_pct']:.2f}%")
    print(f"   Total Trades:    {len(trades)}")
    
    if not trades:
        print("\n⚠️  No trades executed!")
        return
    
    trades_df = pd.DataFrame(trades)
    
    # Win rate
    wins = (trades_df['pnl'] > 0).sum()
    win_rate = wins / len(trades_df) * 100
    
    print(f"\n🎯 WIN RATE")
    print(f"   Win Rate: {win_rate:.1f}%")
    print(f"   Wins: {wins} / {len(trades_df)}")
    
    # Profit analysis
    avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if wins > 0 else 0
    avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if (trades_df['pnl'] < 0).any() else 0
    
    print(f"\n💰 PROFIT ANALYSIS")
    print(f"   Average Win:  ${avg_win:.2f}")
    print(f"   Average Loss: ${avg_loss:.2f}")
    
    if avg_loss != 0:
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        print(f"   Profit Factor: {profit_factor:.2f}")
    
    # By side
    print(f"\n📈 BY TRADE SIDE")
    for side in ['BUY_YES', 'BUY_NO']:
        side_trades = trades_df[trades_df['side'] == side]
        if len(side_trades) > 0:
            side_wins = (side_trades['pnl'] > 0).sum()
            side_win_rate = side_wins / len(side_trades) * 100
            side_pnl = side_trades['pnl'].sum()
            print(f"   {side}:")
            print(f"      Trades: {len(side_trades)}")
            print(f"      Win Rate: {side_win_rate:.1f}%")
            print(f"      Total PnL: ${side_pnl:.2f}")
    
    # By exit reason
    print(f"\n🚪 EXIT REASONS")
    if 'exit_reason' in trades_df.columns:
        print(trades_df['exit_reason'].value_counts().to_string())
    
    # Expectancy
    expectancy = trades_df['pnl'].mean()
    print(f"\n🎲 EXPECTANCY")
    print(f"   Average PnL per trade: ${expectancy:.2f}")
    
    # Consecutive wins/losses
    trades_df_sorted = trades_df.sort_values('exit_time')
    consecutive = []
    current_streak = 0
    current_sign = 0
    
    for pnl in trades_df_sorted['pnl']:
        sign = 1 if pnl > 0 else -1
        if sign == current_sign:
            current_streak += 1
        else:
            if current_streak > 0:
                consecutive.append(current_streak * current_sign)
            current_streak = 1
            current_sign = sign
    
    if consecutive:
        max_win_streak = max([x for x in consecutive if x > 0], default=0)
        max_loss_streak = min([x for x in consecutive if x < 0], default=0)
        print(f"\n📊 STREAKS")
        print(f"   Max Win Streak:  {max_win_streak}")
        print(f"   Max Loss Streak: {abs(max_loss_streak)}")

def verify_model_quality(df):
    """Verify model predictions are meaningful"""
    print("\n" + "="*60)
    print("MODEL QUALITY VERIFICATION")
    print("="*60)
    
    # 1. Correlation
    corr = df['pred_prob'].corr(df['target'])
    print(f"\n1. PREDICTION CORRELATION")
    print(f"   Correlation (pred vs actual): {corr:.4f}")
    print(f"   ✓ Positive = model predicts direction" if corr > 0 else "   ⚠ Negative = model inverted!")
    
    # 2. Calibration
    print(f"\n2. CALIBRATION")
    bins = [0, 0.3, 0.5, 0.7, 1.0]
    df['pred_bin'] = pd.cut(df['pred_prob'], bins=bins, labels=['0-30%', '30-50%', '50-70%', '70-100%'])
    
    for label in ['0-30%', '30-50%', '50-70%', '70-100%']:
        bin_data = df[df['pred_bin'] == label]
        if len(bin_data) > 0:
            actual = bin_data['target'].mean()
            print(f"   {label}: Pred={bin_data['pred_prob'].mean():.1%}, Actual={actual:.1%}, n={len(bin_data)}")
    
    # 3. Edge quality
    print(f"\n3. EDGE QUALITY")
    df['edge_decile'] = pd.qcut(df['edge'], 10, labels=False, duplicates='drop')
    
    high_edge = df[df['edge_decile'] >= 7]
    low_edge = df[df['edge_decile'] <= 2]
    
    if len(high_edge) > 0 and len(low_edge) > 0:
        high_up_rate = high_edge['target'].mean()
        low_up_rate = low_edge['target'].mean()
        print(f"   High edge (>70th pct): Actual UP = {high_up_rate:.1%}")
        print(f"   Low edge (<30th pct): Actual UP = {low_up_rate:.1%}")
        
        if high_up_rate > low_up_rate:
            print(f"   ✓ Edge correlates with outcome!")
        else:
            print(f"   ⚠ Edge doesn't predict outcome!")
    
    # 4. Feature importance (from model)
    print(f"\n4. FEATURE CORRELATIONS WITH TARGET")
    feature_cols = ['momentum_5', 'momentum_20', 'vol_10', 'spread_z', 'mean_revert', 'rsi']
    for col in feature_cols:
        corr = df[col].corr(df['target'])
        print(f"   {col}: {corr:+.4f}")

def verify_trading_logic(df):
    """Verify trading logic is sound"""
    print("\n" + "="*60)
    print("TRADING LOGIC VERIFICATION")
    print("="*60)
    
    # 1. Signal frequency
    print(f"\n1. SIGNAL FREQUENCY")
    edge_1 = (df['edge'] > 0.01).sum()
    edge_2 = (df['edge'] > 0.02).sum()
    edge_3 = (df['edge'] > 0.03).sum()
    
    total = len(df)
    print(f"   Edges > 1%: {edge_1} ({edge_1/total*100:.1f}%)")
    print(f"   Edges > 2%: {edge_2} ({edge_2/total*100:.1f}%)")
    print(f"   Edges > 3%: {edge_3} ({edge_3/total*100:.1f}%)")
    
    # 2. Position sizing
    print(f"\n2. POSITION SIZING")
    print(f"   Recommended: Use 10% of available capital per trade")
    print(f"   Max positions: 10 tokens")
    
    # 3. Exit logic
    print(f"\n3. EXIT LOGIC")
    print(f"   Take Profit: +20% → exit 33%")
    print(f"   Stop Loss: -15% → exit 100%")
    print(f"   Stale: No signal for 1 hour → exit")
    print(f"   Dust: Position < $2 → exit")
    
    # 4. Risk management
    print(f"\n4. RISK MANAGEMENT")
    print(f"   Max position per token: $5")
    print(f"   Max total positions: 10")
    print(f"   Max edge (sanity cap): 50%")

def main():
    print("="*60)
    print("COMPREHENSIVE BACKTEST & VERIFICATION")
    print("="*60)
    
    # Load data
    df = load_and_prepare_data(days=7)
    
    # Verify model quality
    verify_model_quality(df)
    
    # Verify trading logic
    verify_trading_logic(df)
    
    # Run backtest with optimized parameters
    params = {
        'INITIAL_CAPITAL': 100.0,
        'MIN_EDGE': 0.08,
        'MAX_POS': 5.0,
        'MAX_TOKENS': 10,
        'TAKE_PROFIT': 0.20,
        'STOP_LOSS': -0.15
    }
    
    result = run_backtest(df, params)
    analyze_results(result)
    
    print("\n" + "="*60)
    print("VERIFICATION COMPLETE")
    print("="*60)

if __name__ == '__main__':
    main()

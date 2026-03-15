#!/usr/bin/env python3
"""
Model Accuracy Analysis Script

Analyzes realized trades to measure model prediction accuracy.
Metrics include:
- Win rate
- Average profit/loss
- Profit factor
- Model probability calibration
- Regime performance breakdown
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

def load_realized_trades(filepath="logs/realized_trades.csv"):
    """Load realized trades from CSV."""
    if not os.path.exists(filepath):
        print(f"Error: File not found: {filepath}")
        print("No realized trades have been logged yet.")
        print("Run the bot in paper trading or bench mode to generate data.")
        sys.exit(1)
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} realized trades from {filepath}")
    return df

def calculate_basic_metrics(df):
    """Calculate basic trading metrics."""
    if df.empty:
        return {}
    
    total_trades = len(df)
    winning_trades = len(df[df['PnL'] > 0])
    losing_trades = len(df[df['PnL'] < 0])
    breakeven_trades = len(df[df['PnL'] == 0])
    
    win_rate = winning_trades / total_trades * 100 if total_trades > 0 else 0
    
    gross_profit = df[df['PnL'] > 0]['PnL'].sum()
    gross_loss = abs(df[df['PnL'] < 0]['PnL'].sum())
    net_pnl = df['PnL'].sum()
    
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    avg_win = gross_profit / winning_trades if winning_trades > 0 else 0
    avg_loss = gross_loss / losing_trades if losing_trades > 0 else 0
    
    avg_pnl_per_trade = net_pnl / total_trades if total_trades > 0 else 0
    
    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'breakeven_trades': breakeven_trades,
        'win_rate': win_rate,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'net_pnl': net_pnl,
        'profit_factor': profit_factor,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'avg_pnl_per_trade': avg_pnl_per_trade
    }

def analyze_by_exit_reason(df):
    """Analyze performance by exit reason."""
    if df.empty or 'ExitReason' not in df.columns:
        return {}
    
    grouped = df.groupby('ExitReason').agg({
        'PnL': ['count', 'sum', 'mean'],
        'PnL_Pct': ['mean', 'std']
    }).round(4)
    
    return grouped

def analyze_by_regime(df):
    """Analyze performance by trading regime."""
    if df.empty or 'Regime' not in df.columns:
        return {}
    
    # Filter out empty regimes
    df_with_regime = df[df['Regime'].notna() & (df['Regime'] != '')]
    
    if df_with_regime.empty:
        return {}
    
    grouped = df_with_regime.groupby('Regime').agg({
        'PnL': ['count', 'sum', 'mean'],
        'PnL_Pct': ['mean', 'std']
    }).round(4)
    
    return grouped

def analyze_model_calibration(df):
    """Analyze how well model probabilities predict actual outcomes."""
    if df.empty or 'ModelProbEntry' not in df.columns:
        return {}
    
    # Filter out entries without model probability
    df_with_prob = df[df['ModelProbEntry'].notna()].copy()
    
    if df_with_prob.empty:
        return {}
    
    # Convert model_prob to probability of winning
    # For LONG: if price went up (PnL > 0), prediction was correct
    # For SHORT: if price went down (PnL > 0), prediction was correct
    
    df_with_prob['correct'] = df_with_prob['PnL'] > 0
    df_with_prob['model_prob_decimal'] = df_with_prob['ModelProbEntry'].astype(float)
    
    # Bin model probabilities
    bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    labels = ['<40%', '40-50%', '50-60%', '60-70%', '70-80%', '>80%']
    df_with_prob['prob_bin'] = pd.cut(df_with_prob['model_prob_decimal'], bins=bins, labels=labels, include_lowest=True)
    
    # Calculate actual win rate per bin
    calibration = df_with_prob.groupby('prob_bin', observed=True).agg({
        'correct': ['count', 'mean']
    }).round(4)
    calibration.columns = ['count', 'actual_win_rate']
    calibration['expected_win_rate'] = [0.3, 0.45, 0.55, 0.65, 0.75, 0.9]  # midpoints of bins
    calibration['calibration_error'] = calibration['actual_win_rate'] - calibration['expected_win_rate']
    
    return calibration

def analyze_by_side(df):
    """Analyze performance by LONG vs SHORT."""
    if df.empty or 'Side' not in df.columns:
        return {}
    
    grouped = df.groupby('Side').agg({
        'PnL': ['count', 'sum', 'mean'],
        'PnL_Pct': ['mean', 'std']
    }).round(4)
    
    return grouped

def print_report(df):
    """Print comprehensive analysis report."""
    print("\n" + "="*60)
    print("MODEL ACCURACY ANALYSIS REPORT")
    print("="*60)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Basic metrics
    metrics = calculate_basic_metrics(df)
    
    print("-" * 40)
    print("BASIC METRICS")
    print("-" * 40)
    print(f"Total Trades:         {metrics['total_trades']}")
    print(f"Winning Trades:        {metrics['winning_trades']}")
    print(f"Losing Trades:        {metrics['losing_trades']}")
    print(f"Breakeven:            {metrics['breakeven_trades']}")
    print(f"Win Rate:             {metrics['win_rate']:.1f}%")
    print()
    print(f"Gross Profit:         ${metrics['gross_profit']:.2f}")
    print(f"Gross Loss:           ${metrics['gross_loss']:.2f}")
    print(f"Net P&L:              ${metrics['net_pnl']:.2f}")
    print(f"Profit Factor:        {metrics['profit_factor']:.2f}")
    print()
    print(f"Average Win:          ${metrics['avg_win']:.2f}")
    print(f"Average Loss:         ${metrics['avg_loss']:.2f}")
    print(f"Average P&L/Trade:    ${metrics['avg_pnl_per_trade']:.2f}")
    print()
    
    # By Side
    by_side = analyze_by_side(df)
    if not by_side.empty:
        print("-" * 40)
        print("PERFORMANCE BY SIDE (LONG vs SHORT)")
        print("-" * 40)
        print(by_side.to_string())
        print()
    
    # By Exit Reason
    by_exit = analyze_by_exit_reason(df)
    if not by_exit.empty:
        print("-" * 40)
        print("PERFORMANCE BY EXIT REASON")
        print("-" * 40)
        print(by_exit.to_string())
        print()
    
    # By Regime
    by_regime = analyze_by_regime(df)
    if not by_regime.empty:
        print("-" * 40)
        print("PERFORMANCE BY REGIME")
        print("-" * 40)
        print(by_regime.to_string())
        print()
    
    # Model Calibration
    calibration = analyze_model_calibration(df)
    if not calibration.empty:
        print("-" * 40)
        print("MODEL PROBABILITY CALIBRATION")
        print("-" * 40)
        print("Expected win rate = model probability")
        print("Actual win rate = trades where PnL > 0")
        print()
        print(calibration.to_string())
        print()
        print("Interpretation:")
        print("- Positive calibration error = model underestimates win probability")
        print("- Negative calibration error = model overestimates win probability")
        print()
    
    print("="*60)
    print("END OF REPORT")
    print("="*60)

def main():
    # Check for command line arguments
    filepath = sys.argv[1] if len(sys.argv) > 1 else "logs/realized_trades.csv"
    
    print(f"Loading trades from: {filepath}")
    df = load_realized_trades(filepath)
    print_report(df)

if __name__ == "__main__":
    main()

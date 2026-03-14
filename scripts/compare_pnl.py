import pandas as pd
import argparse
import os
import logging
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("compare_pnl")

def compare_pnl(paper_log, bench_log):
    if not os.path.exists(paper_log) or not os.path.exists(bench_log):
        logger.error("One or more log files missing.")
        return

    paper_df = pd.read_csv(paper_log)
    bench_df = pd.read_csv(bench_log)
    
    logger.info(f"Paper Trades: {len(paper_df)}")
    logger.info(f"Bench Trades: {len(bench_df)}")
    
    # Calculate cumulative PnL
    # The columns are actually: Timestamp,OrderID,TokenID,Side,FillPrice,Size,FeeUSDC,VirtualBalance
    if 'VirtualBalance' in paper_df.columns:
        paper_pnl = paper_df['VirtualBalance']
    elif 'balance' in paper_df.columns:
        paper_pnl = paper_df['balance']
    else:
        paper_pnl = paper_df['Size'] * paper_df['FillPrice']
        
    if 'VirtualBalance' in bench_df.columns:
        bench_pnl = bench_df['VirtualBalance']
    elif 'balance' in bench_df.columns:
        bench_pnl = bench_df['balance']
    else:
        bench_pnl = bench_df['Size'] * bench_df['FillPrice']

    # Divergence Analysis
    # Align by timestamp (approximate)
    plt.figure(figsize=(10, 6))
    plt.plot(paper_pnl, label="Live/Paper Execution")
    plt.plot(bench_pnl, label="Backtest/Bench Strategy")
    plt.title("PnL Divergence: Paper vs Bench")
    plt.xlabel("Trade Number")
    plt.ylabel("Equity ($)")
    plt.legend()
    plt.grid(True)
    
    output_img = "logs/pnl_divergence.png"
    plt.savefig(output_img)
    logger.info(f"Divergence plot saved to {output_img}")
    
    # Stats
    paper_final = paper_pnl.iloc[-1] if not paper_pnl.empty else 0
    bench_final = bench_pnl.iloc[-1] if not bench_pnl.empty else 0
    divergence = bench_final - paper_final
    
    print("\n--- PnL Divergence Summary ---")
    print(f"Bench Final Equity:  ${bench_final:,.2f}")
    print(f"Paper Final Equity:  ${paper_final:,.2f}")
    print(f"Total Divergence:    ${divergence:,.2f} ({ (divergence/bench_final)*100 if bench_final !=0 else 0:.2f}%)")
    print("------------------------------\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Paper vs Bench PnL")
    parser.add_argument("--paper", type=str, default="logs/paper_trades.csv", help="Path to paper_trades.csv")
    parser.add_argument("--bench", type=str, default="logs/bench_trades.csv", help="Path to bench_trades.csv")
    
    args = parser.parse_args()
    compare_pnl(args.paper, args.bench)

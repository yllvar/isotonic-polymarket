import asyncio
import pandas as pd
import numpy as np
from run_bench import run_bench

async def sweep_parameters():
    print("============================================================")
    print(" EVIDENCE-BASED PARAMETER SWEEP: MIN_SIGNAL_EDGE ")
    print("============================================================")
    
    edges = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    results = []
    
    for edge in edges:
        print(f"Testing MIN_SIGNAL_EDGE = {edge:.2f} ...", end="", flush=True)
        res = await run_bench(days=1, overrides={"MIN_SIGNAL_EDGE": edge})
        
        results.append({
            "edge": edge,
            "pnl": res["total_pnl"],
            "pnl_pct": res["pnl_pct"],
            "fills": res["fill_count"]
        })
        print(f" PnL: ${res['total_pnl']:+.2f} ({res['fill_count']} fills)")

    df = pd.DataFrame(results)
    print("\n============================================================")
    print(" SWEEP RESULTS ")
    print("============================================================")
    print(df.sort_values("pnl", ascending=False).to_string(index=False))
    
    best = df.loc[df["pnl"].idxmax()]
    print("\n============================================================")
    print(f" EVIDENCE-BASED OPTIMAL: MIN_SIGNAL_EDGE = {best['edge']:.2f} ")
    print(f" Expected 24h PnL: ${best['pnl']:+.2f} ")
    print("============================================================")

if __name__ == "__main__":
    asyncio.run(sweep_parameters())

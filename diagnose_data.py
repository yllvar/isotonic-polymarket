import sqlite3
import pandas as pd
import numpy as np

def diagnose_data():
    db_path = "data_lake/polymarket.db"
    conn = sqlite3.connect(db_path)
    
    print("--- Table Sizes ---")
    snapshots = pd.read_sql("SELECT token_id, count(*) as count, min(timestamp) as min_ts, max(timestamp) as max_ts FROM l2_snapshots GROUP BY token_id", conn)
    executions = pd.read_sql("SELECT token_id, count(*) as count, min(timestamp) as min_ts, max(timestamp) as max_ts FROM subgraph_executions GROUP BY token_id", conn)
    
    print("\nSnapshots per token:")
    print(snapshots.head())
    
    print("\nExecutions per token:")
    print(executions.head())
    
    # Check overlap
    overlap = set(snapshots["token_id"]) & set(executions["token_id"])
    print(f"\nTokens in Snapshots: {len(snapshots)}")
    print(f"Tokens in Executions: {len(executions)}")
    print(f"Overlapping Tokens: {len(overlap)}")
    
    # Time window comparison
    if not snapshots.empty and not executions.empty:
        print(f"\nSnapshots Time Range: {snapshots['min_ts'].min()} to {snapshots['max_ts'].max()}")
        print(f"Executions Time Range: {executions['min_ts'].min()} to {executions['max_ts'].max()}")
    
    conn.close()

if __name__ == "__main__":
    diagnose_data()

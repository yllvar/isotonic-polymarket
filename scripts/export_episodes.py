import sqlite3
import pandas as pd
import argparse
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("export_episodes")

def export_episodes(db_path, output_dir, window_h=24):
    if not os.path.exists(db_path):
        logger.error(f"Database not found: {db_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    
    # Identify unique tokens
    tokens = pd.read_sql("SELECT DISTINCT token_id FROM trades", conn)['token_id'].tolist()
    logger.info(f"Found {len(tokens)} unique tokens in database.")

    for token in tokens:
        logger.info(f"Exporting episodes for token: {token}")
        df = pd.read_sql(f"SELECT * FROM trades WHERE token_id = '{token}' ORDER BY timestamp ASC", conn)
        
        if df.empty:
            continue
            
        # Create episodes based on time windows or simple splits
        df['dt'] = pd.to_datetime(df['timestamp'], unit='s')
        
        # Simple split by N-hour windows
        start_time = df['timestamp'].min()
        df['episode_idx'] = ((df['timestamp'] - start_time) // (window_h * 3600)).astype(int)
        
        for idx, episode_df in df.groupby('episode_idx'):
            output_path = os.path.join(output_dir, f"{token}_{idx}.parquet")
            
            # Remove helper column before export
            export_df = episode_df.drop(columns=['dt'])
            export_df.to_parquet(output_path, index=False)
            
    conn.close()
    logger.info("Export complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export training episodes from polymarket.db")
    parser.add_argument("--db", type=str, default="data/polymarket.db", help="Path to SQLite DB")
    parser.add_argument("--out", type=str, default="data/training_episodes", help="Output directory")
    parser.add_argument("--window", type=int, default=24, help="Episode window in hours")
    
    args = parser.parse_args()
    export_episodes(args.db, args.out, args.window)

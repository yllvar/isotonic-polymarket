import sqlite3
import pandas as pd
import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class EpisodeManager:
    """
    Slices the Polymarket SQLite Data Lake into portable 'Episodes' 
    for standardized backtesting bench runs.
    """
    def __init__(self, db_path="data_lake/polymarket.db"):
        self.db_path = db_path

    def get_episode(self, start_timestamp, end_timestamp, token_ids=None):
        """
        Extracts snapshots, executions, and settlements for a given time window.
        """
        conn = sqlite3.connect(self.db_path)
        
        # 1. Snapshots (Features)
        token_filter = ""
        params = [start_timestamp, end_timestamp]
        if token_ids:
            token_filter = f"AND token_id IN ({','.join(['?']*len(token_ids))})"
            params.extend(token_ids)
            
        snapshots_df = pd.read_sql(f"""
            SELECT * FROM l2_snapshots 
            WHERE timestamp >= ? AND timestamp <= ? {token_filter}
            ORDER BY timestamp ASC
        """, conn, params=params)
        
        # 2. Executions (Ground Truth Tape)
        executions_df = pd.read_sql(f"""
            SELECT * FROM subgraph_executions 
            WHERE timestamp >= ? AND timestamp <= ? {token_filter}
            ORDER BY timestamp ASC
        """, conn, params=params[:2+ (len(token_ids) if token_ids else 0)])
        
        # 3. Settlements (Outcomes)
        # Settlements might happen AFTER the end_timestamp, so we fetch all relevant for the tokens
        settlements_df = pd.read_sql(f"""
            SELECT * FROM settlements 
            WHERE timestamp >= ?
        """, conn, params=[start_timestamp])
        
        conn.close()
        
        return {
            "metadata": {
                "start": start_timestamp,
                "end": end_timestamp,
                "tokens": token_ids,
                "generated_at": datetime.now().isoformat()
            },
            "snapshots": snapshots_df,
            "executions": executions_df,
            "settlements": settlements_df
        }

    def export_episode(self, start_ts, end_ts, output_path, token_ids=None):
        """Saves an episode to a portable JSON format."""
        episode = self.get_episode(start_ts, end_ts, token_ids)
        
        # Convert DataFrames to dicts for JSON serialization
        data = {
            "metadata": episode["metadata"],
            "snapshots": episode["snapshots"].to_dict(orient="records"),
            "executions": episode["executions"].to_dict(orient="records"),
            "settlements": episode["settlements"].to_dict(orient="records")
        }
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
            
        logger.info(f"Exported episode to {output_path} ({len(data['snapshots'])} snapshots)")

if __name__ == "__main__":
    # Example usage: Export last 24 hours
    import time
    manager = EpisodeManager()
    now = time.time()
    day_ago = now - 86400
    manager.export_episode(day_ago, now, "outputs/episodes/last_24h_all.json")

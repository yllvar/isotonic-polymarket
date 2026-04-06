import sqlite3
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

_data_lake = os.getenv("DATA_LAKE_PATH", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_lake"))
DB_PATH = os.path.join(_data_lake, "polymarket.db")

def get_connection():
    """Returns a connected SQLite session, ensuring directory creation."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    # Return row objects for easier dictionary-like access later
    conn.row_factory = sqlite3.Row 
    return conn

def init_db():
    """Initializes the SQLite schema for the continuous temporal data lake."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # TABLE 1: Periodic L2 State Snapshots (The ML 'Features')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS l2_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp REAL NOT NULL,
        token_id TEXT NOT NULL,
        best_bid REAL,
        best_ask REAL,
        mid_price REAL,
        spread REAL,
        sentiment REAL,
        UNIQUE(timestamp, token_id)
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS subgraph_executions (
        id TEXT PRIMARY KEY, -- Goldsky Event ID guarantees uniqueness
        timestamp REAL NOT NULL,
        token_id TEXT NOT NULL,
        execution_price REAL NOT NULL,
        size_usdc REAL NOT NULL,
        size_shares REAL NOT NULL
    )
    ''')

    # TABLE 3: Market Settlement Outcomes
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS settlements (
        condition_id TEXT PRIMARY KEY,
        timestamp REAL NOT NULL,
        outcome_price REAL NOT NULL -- 1.0 for Yes won, 0.0 for No won
    )
    ''')
    
    # Create indexes for blazing fast temporal JOINs
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_snapshots_token_time ON l2_snapshots(token_id, timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_executions_token_time ON subgraph_executions(token_id, timestamp)')
    
    conn.commit()
    conn.close()
    logger.info(f"Database schema initialized successfully at {DB_PATH}")

if __name__ == "__main__":
    init_db()

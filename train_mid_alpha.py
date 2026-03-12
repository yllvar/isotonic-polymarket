import sqlite3
import pandas as pd
import numpy as np
import logging
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_mid_dataset(db_path, horizon_sec=300): # 5 min horizon
    conn = sqlite3.connect(db_path)
    
    logger.info("Loading snapshots for Mid-Alpha training...")
    snapshots = pd.read_sql("SELECT * FROM l2_snapshots ORDER BY timestamp", conn)
    conn.close()
    
    if snapshots.empty:
        return None
    
    # Self-join to find mid price N seconds in the future
    logger.info(f"Computing Future Mid target (Horizon: {horizon_sec}s)...")
    snaps_sorted = snapshots.sort_values('timestamp')
    snaps_sorted['timestamp_future'] = snaps_sorted['timestamp'] + horizon_sec
    
    future_snaps = snapshots[['timestamp', 'token_id', 'mid_price']].sort_values('timestamp').rename(
        columns={'mid_price': 'future_mid', 'timestamp': 'ts_future_found'}
    )

    # We want the mid price closest to snapshot['timestamp'] + horizon
    df = pd.merge_asof(
        snaps_sorted,
        future_snaps,
        left_on='timestamp_future',
        right_on='ts_future_found',
        by='token_id',
        direction='nearest',
        tolerance=60 # Must find a snapshot within 1 min of target
    )
    
    # Drop rows where we didn't find a future mid
    df = df.dropna(subset=['future_mid'])
    
    # Target: 1 if future_mid > current mid_price, else 0
    df['target'] = (df['future_mid'] > df['mid_price']).astype(int)
    
    logger.info(f"Total labeled samples: {len(df)}")
    return df

def engineer_features(df):
    # Same features as production but using the already loaded dataframe
    df = df.copy().sort_values(['token_id', 'timestamp'])
    
    def compute_rsi(series, period=14):
        delta = series.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = -delta.where(delta < 0, 0).rolling(period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    tokens = df['token_id'].unique()
    dfs = []
    
    for token in tokens:
        tdf = df[df['token_id'] == token].copy()
        tdf["momentum_5"] = tdf["mid_price"].pct_change(5)
        tdf["momentum_20"] = tdf["mid_price"].pct_change(20)
        tdf["vol_10"] = tdf["mid_price"].rolling(10).std()
        tdf["spread_z"] = (tdf["spread"] - tdf["spread"].rolling(50).mean()) / tdf["spread"].rolling(50).std()
        tdf["mean_revert"] = tdf["mid_price"] - tdf["mid_price"].rolling(30).mean()
        tdf["rsi"] = compute_rsi(tdf["mid_price"])
        tdf["sentiment"] = tdf["sentiment"].fillna(0.5)
        dfs.append(tdf)
    
    df = pd.concat(dfs)
    
    # Handle Inf and Nan
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    
    features = ["mid_price", "spread", "momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment"]
    X = df[features].astype(np.float32)
    y = df["target"]
    return X, y

def train():
    df = load_mid_dataset("data_lake/polymarket.db")
    if df is None or len(df) < 100:
        logger.error("Insufficient data for training.")
        return
        
    X, y = engineer_features(df)
    logger.info(f"Training on {len(X)} records with {X.shape[1]} features...")
    
    base_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    
    # Isotonic Calibration
    calibrated_model = CalibratedClassifierCV(base_model, method='isotonic', cv=TimeSeriesSplit(n_splits=3))
    calibrated_model.fit(X, y)
    
    # Eval
    probs = calibrated_model.predict_proba(X)[:, 1]
    logger.info(f"--- Mid-Alpha Eval ---")
    logger.info(f"Brier:   {brier_score_loss(y, probs):.4f}")
    logger.info(f"AUC:     {roc_auc_score(y, probs):.4f}")
    logger.info(f"LogLoss: {log_loss(y, probs):.4f}")
    
    joblib.dump(calibrated_model, "live_model.pkl")
    logger.info("Saved high-density Mid-Alpha model to live_model.pkl")

if __name__ == "__main__":
    train()

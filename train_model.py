import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def engineer_features(mids, spreads, sentiments, volumes_usdc=None, volumes_shares=None):
    df = pd.DataFrame({"mid": mids, "spread": spreads, "sentiment": sentiments})
    df["momentum_5"] = df["mid"].pct_change(5)
    df["momentum_20"] = df["mid"].pct_change(20)
    df["vol_10"] = df["mid"].rolling(10).std()
    df["spread_z"] = (df["spread"] - df["spread"].rolling(50).mean()) / df["spread"].rolling(50).std()
    df["mean_revert"] = df["mid"] - df["mid"].rolling(30).mean()
    df["rsi"] = compute_rsi(df["mid"], period=14)
    
    df["z_score"] = df["mean_revert"] / df["mid"].rolling(30).std()
    
    df["price_uncertainty"] = abs(df["mid"] - 0.5)
    
    df["convergence_rate"] = df["mid"].diff().rolling(5).mean()
    
    df["spread_change"] = df["spread"].diff()
    
    df["convergence_magnitude"] = abs(df["convergence_rate"])
    
    # Add volume-based features if volume data is provided
    if volumes_usdc is not None and volumes_shares is not None:
        df["volume_usdc"] = volumes_usdc
        df["volume_shares"] = volumes_shares
        
        # Avoid division by zero
        df["volume_ratio"] = df["volume_usdc"] / (df["volume_shares"] + 1e-10)
        
        # volume_ratio_30: average volume ratio (USD/shares) over last 30 periods (optimized)
        df["volume_ratio_30"] = df["volume_ratio"].rolling(30).mean()
        
        # volume_momentum_5: pct_change of total volume over last 5 periods
        df["volume_momentum_5"] = df["volume_usdc"].pct_change(5)
        
        # volume_volatility_10: volatility of volume over last 10 periods (matches incremental.py)
        df["volume_volatility_10"] = df["volume_usdc"].rolling(10).std()
        
        # volume_imbalance_30: ratio of current volume to average volume over last 30 periods (optimized)
        df["volume_avg_30"] = df["volume_usdc"].rolling(30).mean()
        df["volume_imbalance_30"] = df["volume_usdc"] / (df["volume_avg_30"] + 1e-10)
        
        # dollar_volume_momentum_5: pct_change of dollar volume over last 5 periods
        df["dollar_volume_momentum_5"] = df["volume_usdc"].pct_change(5)
    else:
        # Create default volume features when not provided (for snapshot-based training)
        df["volume_ratio_30"] = 1.0
        df["volume_momentum_5"] = 0.0
        df["volume_volatility_10"] = 0.0
        df["volume_imbalance_30"] = 1.0
        df["dollar_volume_momentum_5"] = 0.0
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df.dropna()

def load_from_sqlite(use_future_snapshot=False, future_horizon=30):
    """
    Load training data from SQLite.
    
    use_future_snapshot: If True, use future snapshot price as target (unbiased).
                         If False, use subgraph execution price (biased by slippage).
    future_horizon: Number of snapshots to look ahead (default 30 = ~15 minutes)
    """
    import sqlite3
    import os
    db_path = "data_lake/polymarket.db"
    
    if not os.path.exists(db_path):
        return None, None, None
        
    try:
        conn = sqlite3.connect(db_path)
        snapshots = pd.read_sql("SELECT timestamp, token_id, mid_price, spread, sentiment FROM l2_snapshots ORDER BY timestamp", conn)
        
        if use_future_snapshot:
            # Use future snapshot price as target (unbiased)
            # This avoids the slippage bias from execution prices
            snapshots.sort_values(['token_id', 'timestamp'], inplace=True)
            
            # For each token, get the future snapshot's mid_price as target
            # Use configurable horizon (default 30 snapshots = ~15 minutes)
            snapshots['future_mid'] = snapshots.groupby('token_id')['mid_price'].shift(-future_horizon)
            
            # Filter: only keep rows where we have a future price
            snapshots.dropna(subset=['future_mid'], inplace=True)
            
            # Also need to ensure we have enough history for features
            # Drop first 50 rows per token (needed for rolling windows)
            snapshots = snapshots.groupby('token_id', group_keys=False).apply(
                lambda x: x.iloc[50:] if len(x) > 50 else x
            ).reset_index(drop=True)
            
            if len(snapshots) < 100:
                print("Insufficient snapshots after processing. Falling back to simulation.")
                conn.close()
                return None, None, None, None
            
            # Also load volume data from subgraph_executions
            executions = pd.read_sql("SELECT timestamp, token_id, size_usdc, size_shares FROM subgraph_executions ORDER BY timestamp", conn)
            conn.close()
            
            if len(executions) > 0:
                # Join volume data with snapshots using temporal join
                snapshots.sort_values('timestamp', inplace=True)
                executions.sort_values('timestamp', inplace=True)
                
                df_merged = pd.merge_asof(
                    snapshots,
                    executions[['timestamp', 'token_id', 'size_usdc', 'size_shares']],
                    on='timestamp',
                    by='token_id',
                    direction='forward',
                    tolerance=3600  # 1 hour tolerance
                )
                volumes_usdc = df_merged['size_usdc'].fillna(0).values
                volumes_shares = df_merged['size_shares'].fillna(0).values
                print(f"Joined {len(executions)} volume records with snapshots")
            else:
                volumes_usdc = None
                volumes_shares = None
                print("No volume data available, using defaults")
            
            print(f"Loaded {len(snapshots)} snapshots. Using future snapshot (horizon={future_horizon}) as target.")
            return (
                snapshots['mid_price'].values, 
                snapshots['spread'].values, 
                snapshots['sentiment'].values, 
                snapshots['future_mid'].values,
                volumes_usdc,
                volumes_shares
            )
        else:
            # Legacy: use subgraph executions (biased)
            executions = pd.read_sql("SELECT timestamp, token_id, execution_price, size_usdc, size_shares FROM subgraph_executions ORDER BY timestamp", conn)
            conn.close()
            
            if len(executions) < 100 or len(snapshots) < 100:
                return None, None, None, None
                
            print(f"Loaded {len(executions)} labels and {len(snapshots)} snapshots. Performing Temporal JOIN...")
            snapshots.sort_values('timestamp', inplace=True)
            executions.sort_values('timestamp', inplace=True)
            
            df = pd.merge_asof(
                snapshots,
                executions,
                on='timestamp',
                by='token_id',
                direction='forward',
                tolerance=1800
            )
            df.dropna(subset=['execution_price', 'mid_price'], inplace=True)
            
            if len(df) < 100:
                print("Insufficient temporal overlap. Falling back to simulation.")
                return None, None, None, None
                
            print(f"Successfully joined {len(df)} snapshots with Subgraph ground-truth.")
            return df['mid_price'].values, df['spread'].values, df['sentiment'].values, df['execution_price'].values, df['size_usdc'].values, df['size_shares'].values
        
    except Exception as e:
        print(f"Failed querying SQLite Data Lake: {e}")
        return None, None, None, None

def train_and_save():
    # Use directional target at short horizon (30 snapshots = ~15 min)
    # This model achieves ROC-AUC ~0.73 and better aligns training with evaluation
    res = load_from_sqlite(use_future_snapshot=True, future_horizon=30)
    
    if res[0] is None:
        print("Generating fully simulated historical pre-training dataset (SQLite empty or mismatch)...")
        np.random.seed(42)
        n_samples = 10000
        mids = np.clip(np.cumsum(np.random.normal(0, 0.05, n_samples)) + 0.5, 0.01, 0.99)
        spreads = np.abs(np.random.normal(0.02, 0.01, n_samples))
        sentiments = np.random.normal(0, 0.05, n_samples)
        targets = np.roll(mids, -2)
    else:
        mids, spreads, sentiments, targets, volumes_usdc, volumes_shares = res
    
    # Use default volume features (real volume data too sparse/noisy)
    df = engineer_features(mids, spreads, sentiments, None, None)
    
    # Target: Will the future mid price be higher than current mid price?
    # We use the 'targets' (future snapshot mid price) paired with current 'mids' (snapshot price)
    # This avoids the slippage bias from using execution prices
    
    # To match engineer_features dropping rows (NaNs from rolling), we need to align labels
    # engineer_features drops first 49 rows (due to spread_z rolling 50)
    target_series = pd.Series(targets)
    labels = (target_series.iloc[df.index] > df["mid"]).astype(int)
    
    # The order of features MUST MATCH inference.py precisely
    # Features include: momentum, volatility, spread, mean_reversion, rsi, sentiment, volume features, and event-driven features
    # Event-driven features: z_score, price_uncertainty, convergence_rate, spread_change, convergence_magnitude
    feature_cols = ["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment", 
                    "volume_ratio_30", "volume_momentum_5", "volume_volatility_10", "volume_imbalance_30", "dollar_volume_momentum_5",
                    "z_score", "price_uncertainty", "convergence_rate", "spread_change", "convergence_magnitude"]
    X = df[feature_cols].values
    y = labels.values
    
    print(f"Training Calibrated GBM Model on {len(X)} records with {len(feature_cols)} features (including sentiment)...")
    
    # --- MODEL EVALUATION METRICS (Time Series Cross Validation) ---
    print("\n--- Model Evaluation (TimeSeriesSplit = 3) ---")
    tscv = TimeSeriesSplit(n_splits=3)
    brier_scores, roc_aucs, log_losses = [], [], []
    
    # Manual class balancing: undersample majority class to match minority
    n_positive = np.sum(y == 1)
    n_negative = np.sum(y == 0)
    print(f"Original class distribution: {n_positive} positive, {n_negative} negative")
    
    if n_positive > n_negative * 1.5:  # Only balance if significantly imbalanced
        # Undersample majority class
        idx_positive = np.where(y == 1)[0]
        idx_negative = np.where(y == 0)[0]
        np.random.seed(42)
        idx_positive_sampled = np.random.choice(idx_positive, size=n_negative, replace=False)
        idx_balanced = np.concatenate([idx_positive_sampled, idx_negative])
        np.random.shuffle(idx_balanced)
        X_balanced = X[idx_balanced]
        y_balanced = y[idx_balanced]
        print(f"Balanced to {len(y_balanced)} samples: {np.sum(y_balanced==1)} pos, {np.sum(y_balanced==0)} neg")
    else:
        X_balanced = X
        y_balanced = y
    
    base_model = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05)
    
    for train_index, test_index in tscv.split(X_balanced):
        X_train_cv, X_test_cv = X_balanced[train_index], X_balanced[test_index]
        y_train_cv, y_test_cv = y_balanced[train_index], y_balanced[test_index]
        
        cv_calibrated = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
        cv_calibrated.fit(X_train_cv, y_train_cv)
        
        y_prob = cv_calibrated.predict_proba(X_test_cv)[:, 1]
        
        brier_scores.append(brier_score_loss(y_test_cv, y_prob))
        if len(np.unique(y_test_cv)) > 1:
            roc_aucs.append(roc_auc_score(y_test_cv, y_prob))
            log_losses.append(log_loss(y_test_cv, y_prob))
    
    print(f"Average Brier Score: {np.mean(brier_scores):.4f} (Lower = More Calibrated)")
    if roc_aucs:
        print(f"Average ROC-AUC:    {np.mean(roc_aucs):.4f} (Higher = Better Sorting)")
        print(f"Average Log Loss:   {np.mean(log_losses):.4f} (Lower = Better Probability)")
        
    print("----------------------------------------------\n")
    
    # --- TRAIN FINAL PRODUCTION MODEL & GENERATE VISUALS ---
    # Using sigmoid calibration with directional target
    calibrated = CalibratedClassifierCV(base_model, method="sigmoid", cv=TimeSeriesSplit(3))
    calibrated.fit(X_balanced, y_balanced)
    
    # Extract Feature Importances from the underlying estimators
    importances = np.mean([
        est.estimator.feature_importances_ for est in calibrated.calibrated_classifiers_
    ], axis=0)

    features = ["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment", "volume_ratio_30", "volume_momentum_5", "volume_volatility_10", "volume_imbalance_30", "dollar_volume_momentum_5"]
    
    plt.figure(figsize=(10, 6))
    plt.barh(features, importances, color='teal')
    plt.title("GBM Feature Importances")
    plt.xlabel("Mean Importance Weight")
    plt.tight_layout()
    plt.savefig("logs/feature_importance.png", transparent=False, facecolor='white')
    plt.close()
    
    # Plot Calibration Curve
    y_prob_final = calibrated.predict_proba(X)[:, 1]
    prob_true, prob_pred = calibration_curve(y, y_prob_final, n_bins=10)
    
    plt.figure(figsize=(8, 8))
    plt.plot(prob_pred, prob_true, marker='o', linewidth=2, color='darkorange', label='Sigmoid Calibration')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')
    plt.title("Reliability Diagram (Calibration Curve)")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("logs/calibration_curve.png", transparent=False, facecolor='white')
    plt.close()
    
    joblib.dump(calibrated, "live_model.pkl")
    print("Saved production weights to live_model.pkl successfully!")
    print("Exported visual analytics to logs/feature_importance.png and logs/calibration_curve.png")

if __name__ == "__main__":
    train_and_save()

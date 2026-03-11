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

def engineer_features(mids, spreads, sentiments):
    df = pd.DataFrame({"mid": mids, "spread": spreads, "sentiment": sentiments})
    df["momentum_5"] = df["mid"].pct_change(5)
    df["momentum_20"] = df["mid"].pct_change(20)
    df["vol_10"] = df["mid"].rolling(10).std()
    df["spread_z"] = (df["spread"] - df["spread"].rolling(50).mean()) / df["spread"].rolling(50).std()
    df["mean_revert"] = df["mid"] - df["mid"].rolling(30).mean()
    df["rsi"] = compute_rsi(df["mid"], period=14)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df.dropna()

def load_from_sqlite():
    import sqlite3
    import os
    db_path = "data_lake/polymarket.db"
    
    if not os.path.exists(db_path):
        return None, None, None
        
    try:
        conn = sqlite3.connect(db_path)
        executions = pd.read_sql("SELECT timestamp, token_id, execution_price FROM subgraph_executions ORDER BY timestamp", conn)
        snapshots = pd.read_sql("SELECT timestamp, token_id, spread, sentiment FROM l2_snapshots ORDER BY timestamp", conn)
        conn.close()
        
        if len(executions) < 100:
            return None, None, None
            
        # If harvester hasn't accumulated enough snapshots to join yet, we fake them dynamically 
        # so historical subgraph executions can still be used immediately.
        if len(snapshots) < 100:
            print(f"Found {len(executions)} Subgraph execution labels. Harvester hasn't run sufficiently, simulating L2 features.")
            np.random.seed(42)
            # The execution price is our ground truth
            mids = executions['execution_price'].values 
            spreads = np.clip(mids * 0.05, 0.005, 0.05)
            sentiments = np.random.normal(0, 0.1, len(mids))
            return mids, spreads, sentiments
            
        print(f"Loaded {len(executions)} labels and {len(snapshots)} snapshots. Performing Temporal JOIN...")
        snapshots.sort_values('timestamp', inplace=True)
        executions.sort_values('timestamp', inplace=True)
        
        # Temporal AsOf Join: For each snapshot recorded, strictly pair it with the NEXT available execution price (future knowledge)
        df = pd.merge_asof(
            snapshots,
            executions,
            on='timestamp',
            by='token_id',
            direction='forward',
            tolerance=1800 # 30 mins
        )
        df.dropna(subset=['execution_price'], inplace=True)
        
        if len(df) < 100:
            print("Insufficient temporal overlap between Harvester and Subgraph. Falling back to simulation.")
            return None, None, None
            
        print(f"Successfully joined {len(df)} live snapshots with Subgraph execution ground-truth.")
        return df['execution_price'].values, df['spread'].values, df['sentiment'].values
        
    except Exception as e:
        print(f"Failed querying SQLite Data Lake: {e}")
        return None, None, None

def train_and_save():
    mids, spreads, sentiments = load_from_sqlite()
    
    if mids is None:
        print("Generating fully simulated historical pre-training dataset (SQLite empty)...")
    

        np.random.seed(42)
        n_samples = 10000
        
        # Simulate a mean-reverting volatile market
        mids = np.clip(np.cumsum(np.random.normal(0, 0.05, n_samples)) + 0.5, 0.01, 0.99)
        spreads = np.abs(np.random.normal(0.02, 0.01, n_samples))
        sentiments = np.random.normal(0, 0.05, n_samples)
        
    df = engineer_features(mids, spreads, sentiments)
    
    # We predict if the price will be higher 2 ticks into the future (~60s at 30s snap rate)
    future_returns = df["mid"].shift(-2) - df["mid"]

    # Drop NaNs created by shifting
    df = df.iloc[:-2]
    future_returns = future_returns.iloc[:-2]

    
    labels = (future_returns > 0).astype(int)
    
    # The order of features MUST MATCH incremental.py precisely
    # incremental.py produces: ["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment"]
    X = df[["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment"]].values
    y = labels.values
    
    print(f"Training Calibrated GBM Model on {len(X)} records with 7 features...")
    
    # --- MODEL EVALUATION METRICS (Time Series Cross Validation) ---
    print("\n--- Model Evaluation (TimeSeriesSplit = 3) ---")
    tscv = TimeSeriesSplit(n_splits=3)
    brier_scores, roc_aucs, log_losses = [], [], []
    
    base_model = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05)
    
    for train_index, test_index in tscv.split(X):
        X_train_cv, X_test_cv = X[train_index], X[test_index]
        y_train_cv, y_test_cv = y[train_index], y[test_index]
        
        cv_calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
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
    calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv=TimeSeriesSplit(3))
    calibrated.fit(X, y)
    
    # Extract Feature Importances from the underlying estimators
    importances = np.mean([
        est.estimator.feature_importances_ for est in calibrated.calibrated_classifiers_
    ], axis=0)
    
    features = ["momentum_5", "momentum_20", "vol_10", "spread_z", "mean_revert", "rsi", "sentiment"]
    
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
    plt.plot(prob_pred, prob_true, marker='o', linewidth=2, color='darkorange', label='Isotonic Calibration')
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

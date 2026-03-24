"""
anomaly_detector.py
───────────────────
Reads dimensional sensor data (CSV or simulated stream) and applies
Isolation Forest to flag anomalous readings in real-time.

Usage:
    python anomaly_detector.py --input ../../data/sample_sensor_log.csv
    python anomaly_detector.py --simulate          # generate synthetic data
"""

import utils.http_session
import utils.transport
import utils.session
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH   = "isolation_forest_model.joblib"
SCALER_PATH  = "scaler.joblib"
NOMINAL_MM   = 50.0
NORMAL_SIGMA = 0.15   # expected normal variation (mm)


# ── Data generation ────────────────────────────────────────────────────────────
def generate_synthetic_data(n_samples: int = 600, anomaly_rate: float = 0.05) -> pd.DataFrame:
    """Generate synthetic sensor readings with realistic noise + anomalies."""
    rng = np.random.default_rng(42)

    n_anomaly = int(n_samples * anomaly_rate)
    n_normal  = n_samples - n_anomaly

    # Normal: Gaussian around nominal + slow drift
    drift  = np.linspace(0, 0.3, n_normal)
    normal = rng.normal(NOMINAL_MM, NORMAL_SIGMA, n_normal) + drift

    # Anomalies: large spikes outside tolerance band
    anomalies = rng.choice([-1, 1], n_anomaly) * rng.uniform(2.0, 4.5, n_anomaly) + NOMINAL_MM

    values = np.concatenate([normal, anomalies])
    labels = np.array([0]*n_normal + [1]*n_anomaly)

    # Shuffle
    idx = rng.permutation(n_samples)
    df  = pd.DataFrame({
        "sample_id": range(1, n_samples + 1),
        "raw_mm":    values[idx].round(3),
        "true_label": labels[idx]   # 0=normal, 1=anomaly (for evaluation only)
    })
    return df


# ── Feature engineering ────────────────────────────────────────────────────────
def extract_features(df: pd.DataFrame, window: int = 8) -> np.ndarray:
    """Extract rolling features for ML: value, deviation, rolling std, rate-of-change."""
    s = df["raw_mm"]
    feat = pd.DataFrame({
        "value":    s,
        "dev_nom":  (s - NOMINAL_MM).abs(),
        "roll_std": s.rolling(window, min_periods=1).std().fillna(0),
        "roc":      s.diff().fillna(0).abs(),
    })
    return feat.values


# ── Train ──────────────────────────────────────────────────────────────────────
def train(df: pd.DataFrame) -> tuple:
    print(f"[ML] Training on {len(df)} samples...")
    X       = extract_features(df)
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X)
    model   = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    model.fit(X_sc)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[ML] Model saved → {MODEL_PATH}")
    return model, scaler


# ── Evaluate ───────────────────────────────────────────────────────────────────
def evaluate(df: pd.DataFrame, model, scaler) -> None:
    X    = extract_features(df)
    X_sc = scaler.transform(X)
    preds  = model.predict(X_sc)        # +1 = normal, -1 = anomaly
    scores = model.score_samples(X_sc)  # lower = more anomalous

    if "true_label" in df.columns:
        true    = df["true_label"].values
        pred_bin = (preds == -1).astype(int)
        tp = int(((pred_bin == 1) & (true == 1)).sum())
        fp = int(((pred_bin == 1) & (true == 0)).sum())
        fn = int(((pred_bin == 0) & (true == 1)).sum())
        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        print(f"\n[EVAL] Precision: {precision:.2f}  Recall: {recall:.2f}  "
              f"TP={tp}  FP={fp}  FN={fn}")

    print("\n[STREAM] Sample-by-sample results:")
    for i, (_, row) in enumerate(df.iterrows()):
        label  = "ANOMALY ⚠️ " if preds[i] == -1 else "normal    "
        print(f"  #{row['sample_id']:>4}  {row['raw_mm']:.3f} mm  →  {label}"
              f"  (score: {scores[i]:+.3f})")
        time.sleep(0.005)  # simulated stream delay


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",    help="Path to sensor CSV log")
    parser.add_argument("--simulate", action="store_true",
                        help="Generate synthetic data instead of reading CSV")
    parser.add_argument("--retrain",  action="store_true",
                        help="Force retrain even if model exists")
    args = parser.parse_args()

    # Load or generate data
    if args.simulate or not args.input:
        print("[DATA] Generating synthetic sensor data...")
        df = generate_synthetic_data(n_samples=300)
        out_csv = os.path.join(os.path.dirname(__file__), "../../data/sample_sensor_log.csv")
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"[DATA] Saved → data/sample_sensor_log.csv  ({len(df)} samples)\n")
    else:
        df = pd.read_csv(args.input)
        # If CSV from C++ (no true_label), we generate data for training
        if "raw_mm" not in df.columns:
            raise ValueError("CSV must have a 'raw_mm' column")
        print(f"[DATA] Loaded {len(df)} samples from {args.input}\n")

    # Train (use first 80% as training set)
    train_df = df.iloc[:int(len(df)*0.8)]
    if args.retrain or not os.path.exists(MODEL_PATH):
        model, scaler = train(train_df)
    else:
        print(f"[ML] Loading existing model from {MODEL_PATH}")
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)

    # Evaluate on full dataset
    evaluate(df, model, scaler)


if __name__ == "__main__":
    main()

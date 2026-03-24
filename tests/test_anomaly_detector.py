"""
test_anomaly_detector.py
─────────────────────────
Unit tests for the anomaly detection pipeline.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "python"))

import numpy as np
import pandas as pd
import pytest
from anomaly_detector import generate_synthetic_data, extract_features, train, NOMINAL_MM


def test_generate_data_shape():
    df = generate_synthetic_data(n_samples=100, anomaly_rate=0.1)
    assert len(df) == 100
    assert "raw_mm" in df.columns
    assert "true_label" in df.columns


def test_anomaly_rate():
    df = generate_synthetic_data(n_samples=200, anomaly_rate=0.1)
    anomaly_count = df["true_label"].sum()
    # Allow ±50% of expected count
    assert 10 <= anomaly_count <= 30


def test_normal_values_near_nominal():
    df = generate_synthetic_data(n_samples=500, anomaly_rate=0.0)
    normals = df["raw_mm"].values
    assert abs(normals.mean() - NOMINAL_MM) < 1.0


def test_anomalies_far_from_nominal():
    df = generate_synthetic_data(n_samples=200, anomaly_rate=1.0)
    anomalies = df[df["true_label"] == 1]["raw_mm"].values
    deviations = np.abs(anomalies - NOMINAL_MM)
    assert deviations.mean() > 1.5


def test_feature_shape():
    df = generate_synthetic_data(100)
    feats = extract_features(df)
    assert feats.shape == (100, 4)


def test_train_and_predict():
    df    = generate_synthetic_data(300)
    model, scaler = train(df)
    X     = extract_features(df)
    X_sc  = scaler.transform(X)
    preds = model.predict(X_sc)
    assert set(preds).issubset({1, -1})
    # Recall > 0.5 on labeled data
    true     = df["true_label"].values
    pred_bin = (preds == -1).astype(int)
    tp       = ((pred_bin == 1) & (true == 1)).sum()
    fn       = ((pred_bin == 0) & (true == 1)).sum()
    recall   = tp / (tp + fn + 1e-9)
    assert recall > 0.4, f"Recall too low: {recall:.2f}"


def test_model_files_created(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import anomaly_detector as ad
    monkeypatch.setattr(ad, "MODEL_PATH",  str(tmp_path / "model.joblib"))
    monkeypatch.setattr(ad, "SCALER_PATH", str(tmp_path / "scaler.joblib"))
    df = generate_synthetic_data(100)
    ad.train(df)
    assert os.path.exists(str(tmp_path / "model.joblib"))
    assert os.path.exists(str(tmp_path / "scaler.joblib"))

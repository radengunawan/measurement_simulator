"""
dashboard.py
────────────
Live terminal dashboard showing rolling sensor readings, anomaly alerts,
and a mini ASCII trend chart. Pulls from the anomaly_detector pipeline.

Usage:
    python dashboard.py
    python dashboard.py --samples 100
"""

import argparse
import time
import os
import sys
import numpy as np
from collections import deque
from anomaly_detector import generate_synthetic_data, extract_features, MODEL_PATH, SCALER_PATH
import joblib

# ── Terminal helpers ───────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
GRAY   = "\033[90m"

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def color(text, c): return f"{c}{text}{RESET}"

def bar(value, nominal=50.0, width=30, warn=0.5, fault=1.5):
    """ASCII bar showing deviation from nominal."""
    dev = value - nominal
    filled = int(abs(dev) / fault * (width // 2))
    filled = min(filled, width // 2)
    mid    = width // 2
    bar    = [" "] * width
    if dev >= 0:
        for i in range(mid, mid + filled):
            bar[i] = "█"
    else:
        for i in range(mid - filled, mid):
            bar[i] = "█"
    bar[mid] = "|"
    bar_str = "".join(bar)
    c = RED if abs(dev) > fault else YELLOW if abs(dev) > warn else GREEN
    return f"[{color(bar_str, c)}]"


def sparkline(values, width=40):
    """Mini ASCII trend line."""
    if len(values) < 2:
        return "─" * width
    mn, mx = min(values), max(values)
    span   = mx - mn or 1
    chars  = " ▁▂▃▄▅▆▇█"
    scaled = [int((v - mn) / span * (len(chars)-1)) for v in values[-width:]]
    return "".join(chars[s] for s in scaled)


# ── Dashboard ──────────────────────────────────────────────────────────────────
def run_dashboard(n_samples: int = 80, interval_s: float = 0.15):
    # Load or train model
    if not os.path.exists(MODEL_PATH):
        print("[DASH] No model found. Generating training data & training...")
        from anomaly_detector import train
        df_train = generate_synthetic_data(500)
        model, scaler = train(df_train)
    else:
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)

    # Generate a fresh stream
    df = generate_synthetic_data(n_samples, anomaly_rate=0.06)

    history   = deque(maxlen=40)
    alerts    = []
    total     = 0
    anomalies = 0

    for _, row in df.iterrows():
        history.append(row["raw_mm"])
        total += 1

        # Single-sample prediction (pad to window)
        window_vals = list(history)
        temp_df     = __import__("pandas").DataFrame({"raw_mm": window_vals})
        feats       = extract_features(temp_df)
        feat_row    = scaler.transform(feats[[-1]])
        pred        = model.predict(feat_row)[0]
        score       = model.score_samples(feat_row)[0]
        is_anomaly  = pred == -1
        if is_anomaly:
            anomalies += 1
            alerts.append((total, row["raw_mm"], score))

        # Render
        clear()
        print(color("═" * 60, CYAN))
        print(color("  🏭  STEEL MILL DIMENSIONAL MEASUREMENT DASHBOARD", BOLD))
        print(color("═" * 60, CYAN))
        print()

        status_c  = RED if is_anomaly else GREEN
        status_lbl = color("⚠  ANOMALY", RED) if is_anomaly else color("✔  NORMAL ", GREEN)

        print(f"  {BOLD}Sample #{total:>4}{RESET}   "
              f"Diameter: {color(f'{row[\"raw_mm\"]:>7.3f} mm', BOLD)}   "
              f"Status: {status_lbl}   Score: {score:+.3f}")
        print()
        print(f"  Deviation: {bar(row['raw_mm'])}")
        print()
        print(f"  Trend (last {min(len(history),40)} samples):")
        print(f"  {sparkline(list(history))}")
        print()

        print(color("─" * 60, GRAY))
        avg = np.mean(list(history))
        std = np.std(list(history))
        print(f"  {BOLD}Stats{RESET}   "
              f"Mean: {avg:.3f} mm   Std: {std:.4f} mm   "
              f"Anomaly rate: {anomalies}/{total} "
              f"({100*anomalies/total:.1f}%)")
        print()

        if alerts:
            print(color("  Recent Alerts:", YELLOW))
            for sid, val, sc in alerts[-5:]:
                print(f"    #{sid:>4}  {val:.3f} mm  score={sc:+.3f}")

        print(color("─" * 60, GRAY))
        print(f"  {GRAY}Press Ctrl+C to stop{RESET}")

        time.sleep(interval_s)

    print("\n[DASH] Stream complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--interval", type=float, default=0.15)
    args = parser.parse_args()
    try:
        run_dashboard(args.samples, args.interval)
    except KeyboardInterrupt:
        print("\n[DASH] Stopped by user.")


if __name__ == "__main__":
    main()

"""
Standalone App 2 — Case Study II: Blood Pressure Hypotension Edge Predictor
Run directly: python app2_hypotension_bp/app.py --model logreg
Compare student task model: --model rf
"""

import argparse
import random
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_features(buf):
    arr = np.asarray(buf[-10:], dtype=float)
    slope = float(np.polyfit(np.arange(len(arr)), arr, 1)[0])
    return [
        float(arr[-1]),
        float(np.mean(arr)),
        float(np.min(arr)),
        float(np.max(arr) - np.min(arr)),
        slope,
        float(arr[-1] - arr[-3]),
    ]


def train_model(kind: str):
    rng = np.random.default_rng(42)
    X, y = [], []
    for i in range(140):
        drop = i % 3 == 0
        base = rng.uniform(76, 90)
        slope = rng.uniform(-1.3, -0.55) if drop else rng.uniform(-0.08, 0.1)
        series = [max(45.0, base + slope * t + rng.normal(0, 1.2)) for t in range(42)]
        for t in range(10, 37):
            X.append(extract_features(series[t - 10 : t]))
            y.append(1 if min(series[t : t + 5]) < 65.0 and series[t - 1] >= 65.0 else 0)
    X, y = np.asarray(X), np.asarray(y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        if kind == "logreg"
        else RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, class_weight="balanced")
    )
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    print(
        f"Model={kind} | Precision={precision_score(y_te, preds):.3f} | "
        f"Recall={recall_score(y_te, preds):.3f} | PR-AUC={average_precision_score(y_te, probs):.3f}"
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = parser.parse_args()
    model = train_model(args.model)

    sbp, dbp = 114.0, 74.0
    history = []
    print("\n--- Live Patient BP Replay (1 step = 1 minute) ---")
    for m in range(1, 30):
        if m >= 8:
            sbp -= random.uniform(0.9, 1.4)
            dbp -= random.uniform(0.6, 1.0)
        map_val = round((sbp + 2.0 * dbp) / 3.0, 2)
        history.append(map_val)
        if map_val < 65.0:
            status, p = "HYPOTENSION_NOW", 1.0
        elif len(history) >= 10:
            p = float(model.predict_proba([extract_features(history)])[0][1])
            status = "RISK_NEXT_5_MIN" if p >= 0.5 else "STABLE"
        else:
            status, p = "WARMING_UP", 0.0
        print(f"min={m:02d} | SBP={sbp:5.1f} DBP={dbp:5.1f} MAP={map_val:5.1f} mmHg | P={p:.2f} | {status}")


if __name__ == "__main__":
    main()

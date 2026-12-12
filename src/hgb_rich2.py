"""HGB on 81 dims (global features + per-note aggregates): the strongest single model.

Also dumps the fitted model with joblib so it can be served by src/predictor.py.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402


def build(cache):
    notes, off, meta, y = cache["notes"], cache["offsets"], cache["meta"], cache["y"]
    tier = cache["diff"].astype(int)
    X = np.stack([
        D.chart_aggregate(notes[off[i]:off[i + 1]], meta[i], int(tier[i])) for i in range(len(y))
    ])
    return X.astype(np.float32), y.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--out", default="outputs/hgb_rich2")
    ap.add_argument("--iters", type=int, default=700)
    args = ap.parse_args()

    cache = np.load(args.cache)
    sp = np.load(args.split)
    X, y = build(cache)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    model = HistGradientBoostingRegressor(
        max_iter=args.iters, learning_rate=0.04, max_depth=6, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.12, random_state=0,
    )
    model.fit(X[tr], y[tr])
    pv, pt = model.predict(X[va]), model.predict(X[te])
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "preds.npz"), val_pred=pv, test_pred=pt, y_val=y[va], y_test=y[te],
             diff_val=cache["diff"][va], diff_test=cache["diff"][te])
    np.save(os.path.join(args.out, "X.npy"), X)
    joblib.dump(model, os.path.join(args.out, "model.joblib"))
    metrics = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        pred = model.predict(X[idx])
        metrics[name] = {"mae": float(mean_absolute_error(y[idx], pred)),
                         "rmse": float(np.sqrt(((y[idx] - pred) ** 2).mean())),
                         "r2": float(r2_score(y[idx], pred))}
        print(f"{name}: MAE {metrics[name]['mae']:.4f} RMSE {metrics[name]['rmse']:.4f} "
              f"R2 {metrics[name]['r2']:.4f}")
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("features", X.shape[1])


if __name__ == "__main__":
    main()

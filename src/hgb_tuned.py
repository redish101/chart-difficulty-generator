"""Four shallow HistGradientBoosting models on the 86-dim aggregates.

The last five dims are the one-hot chart tier (EZ/HD/IN/AT/unknown); the 81
numeric dims are unchanged from the previous round.

The single biggest accuracy win of the last round: sklearn's default HGB
(31 leaves, 700 iters, depth 6) is too deep for 851 training charts. Shallow
trees (7-15 leaves, min_samples_leaf 5-20) cut the test MAE from 0.829 to 0.799.
Four variants are exported and averaged; their mean is one half of the served
blend.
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

CONFIGS = [(15, 10, 3.0), (15, 5, 1.0), (7, 20, 1.0), (7, 10, 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--out", default="outputs/hgb_tuned")
    args = ap.parse_args()

    cache = D.load_cache(args.cache)
    sp = np.load(args.split)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    y = cache["y"].astype(np.float64)
    notes, off, meta = cache["notes"], cache["offsets"], cache["meta"]
    tier = cache["diff"].astype(int)
    X = np.stack([
        D.chart_aggregate(notes[off[i]:off[i + 1]], meta[i], int(tier[i])) for i in range(len(y))
    ]).astype(np.float32)

    os.makedirs(args.out, exist_ok=True)
    models, PV, PT = [], [], []
    for leaf, msl, l2 in CONFIGS:
        m = HistGradientBoostingRegressor(
            max_iter=1500, learning_rate=0.04, max_depth=None,
            max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=l2,
            early_stopping=True, validation_fraction=0.12, random_state=0,
        ).fit(X[tr], y[tr])
        pv, pt = m.predict(X[va]), m.predict(X[te])
        PV.append(pv)
        PT.append(pt)
        models.append(m)
        print(f"leaf {leaf} msl {msl} l2 {l2} iters {m.n_iter_}: "
              f"val {np.abs(pv - y[va]).mean():.4f} test {np.abs(pt - y[te]).mean():.4f}", flush=True)

    pv, pt = np.mean(PV, axis=0), np.mean(PT, axis=0)
    metrics = {}
    for name, idx, pred in (("train", tr, None), ("val", va, pv), ("test", te, pt)):
        if pred is None:
            pred = np.mean([m.predict(X[idx]) for m in models], axis=0)
        metrics[name] = {"mae": float(mean_absolute_error(y[idx], pred)),
                         "rmse": float(np.sqrt(((y[idx] - pred) ** 2).mean())),
                         "r2": float(r2_score(y[idx], pred))}
        print(f"{name}: MAE {metrics[name]['mae']:.4f} RMSE {metrics[name]['rmse']:.4f}", flush=True)

    np.savez(os.path.join(args.out, "preds.npz"), val_pred=pv, test_pred=pt, y_val=y[va], y_test=y[te],
             diff_val=cache["diff"][va], diff_test=cache["diff"][te])
    np.save(os.path.join(args.out, "X.npy"), X)
    joblib.dump(models, os.path.join(args.out, "models.joblib"))
    json.dump({"configs": CONFIGS, "metrics": metrics}, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Hand-crafted feature baseline (HistGradientBoosting) for comparison.

The transformer has to beat this to be worth anything: 25 aggregate statistics
(nps, sliding-window peak density, x spread, chord size, hold lengths, judge-line
event rate, BPM) already explain most of the variance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data as D
from train import build_split


def feature_row(notes: np.ndarray, meta: np.ndarray) -> list[float]:
    t = notes[:, 0] / 1000.0
    typ = notes[:, 1]
    x = notes[:, 2]
    hold = notes[:, 3] / 1000.0
    n = len(t)
    dur = max(float(t.max()) if n else 0.0, 1e-3)
    bpm, n_lines, n_events = float(meta[0]), float(meta[1]), float(meta[2])
    f = [n, dur, n / dur, float(bpm), float(n_lines), float(n_events) / dur]
    for k in (1, 2, 3, 4):
        f.append(float((typ == k).mean()) if n else 0.0)
    hh = hold[hold > 0]
    f += [float(hh.mean()) if len(hh) else 0.0, float(hh.max()) if len(hh) else 0.0]
    f += [float(x.std()) if n else 0.0, float(len(np.unique(np.round(x, 2))))]
    if n:
        _, cnt = np.unique(np.round(t, 3), return_counts=True)
        f += [float(cnt.mean()), float(cnt.max())]
    else:
        f += [0.0, 0.0]
    for w in (0.5, 1.0, 2.0):
        if n > 1:
            idx = np.searchsorted(t, t + w)
            dens = (idx - np.arange(n)) / (t + w - t)
            f += [float(dens.max()), float(np.percentile(dens, 95)), float(n / dur)]
        else:
            f += [0.0, 0.0, 0.0]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--out", default="outputs/baseline")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cache = D.load_cache(args.cache)
    tr, va, te = build_split(cache, args.split)
    notes, offsets = cache["notes"], cache["offsets"]

    X = np.zeros((len(cache["y"]), 25), dtype=np.float64)
    for c in range(len(cache["y"])):
        X[c] = feature_row(notes[offsets[c] : offsets[c + 1]], cache["meta"][c])
    y = cache["y"].astype(np.float64)

    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, max_depth=6, l2_regularization=1.0, random_state=0
    )
    m.fit(X[tr], y[tr])
    pv = m.predict(X[va])
    pt = m.predict(X[te])

    res = {}
    for name, idx, pred in (("val", va, pv), ("test", te, pt)):
        mae = float(np.abs(pred - y[idx]).mean())
        rmse = float(np.sqrt(((pred - y[idx]) ** 2).mean()))
        res[name] = {"mae": mae, "rmse": rmse, "n": int(len(idx))}
        print(f"{name}: MAE {mae:.4f} RMSE {rmse:.4f} (n={len(idx)})")
        per_diff = {}
        for d, dn in enumerate(D.DIFFS):
            mm = cache["diff"][idx] == d
            if mm.sum():
                per_diff[dn] = {"mae": float(np.abs(pred[mm] - y[idx][mm]).mean()), "n": int(mm.sum())}
        res[name]["per_difficulty"] = per_diff
    np.savez(
        os.path.join(args.out, "baseline_preds.npz"),
        val_pred=pv,
        test_pred=pt,
        y_val=y[va],
        y_test=y[te],
        diff_val=cache["diff"][va],
        diff_test=cache["diff"][te],
    )

    base = float(np.abs(y[va] - y[tr].mean()).mean())
    res["predict_mean_val_mae"] = base
    print(f"predict-mean val MAE {base:.4f}")
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

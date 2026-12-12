
"""Quick check: do per-note line-state features add signal on top of the 81 dims?"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

CONFIGS = [(15, 10, 3.0), (7, 20, 1.0)]


def fit_report(X, y, tr, va, te, tag):
    pv, pt = [], []
    for leaf, msl, l2 in CONFIGS:
        m = HistGradientBoostingRegressor(
            max_iter=1500, learning_rate=0.04, max_leaf_nodes=leaf,
            min_samples_leaf=msl, l2_regularization=l2, early_stopping=True,
            validation_fraction=0.12, random_state=0,
        ).fit(X[tr], y[tr])
        pv.append(m.predict(X[va]))
        pt.append(m.predict(X[te]))
    pv, pt = np.mean(pv, 0), np.mean(pt, 0)
    print(f"{tag}: val {np.abs(pv - y[va]).mean():.4f} test {np.abs(pt - y[te]).mean():.4f}", flush=True)
    return pv, pt


def main():
    cache = D.load_cache("cache/charts.npz")
    sp = np.load("cache/split.npz")
    y = cache["y"].astype(np.float64)
    X81 = np.load("outputs/hgb_rich2/X.npy")
    Xl = np.load("outputs/exp/line_feats.npz")["X"]
    names = np.load("outputs/exp/line_feats.npz", allow_pickle=True)["names"]
    assert len(names) == len(y) and (names == cache["name"]).all(), "chart order mismatch"
    print("X81", X81.shape, "Xline", Xl.shape)
    Xl = np.nan_to_num(Xl, nan=0.0, posinf=0.0, neginf=0.0)

    xs = np.concatenate([X81, Xl], 1)
    ytr = y[sp["train"]]
    for j in range(Xl.shape[1]):
        c = np.corrcoef(Xl[sp["train"], j], ytr)[0, 1]
        print(f"f{j:02d} corr {c:+.3f}")
    fit_report(X81, y, sp["train"], sp["val"], sp["test"], "81 dims")
    fit_report(xs, y, sp["train"], sp["val"], sp["test"], "81+26 dims")


if __name__ == "__main__":
    main()

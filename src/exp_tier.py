
"""Does the declared tier (EZ/HD/IN/AT, i.e. the file name) add information?"""
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

CONFIGS = [(15, 10, 3.0), (7, 20, 1.0)]


def hgb(X, y, tr, va, te, tag):
    pv, pt = [], []
    for leaf, msl, l2 in CONFIGS:
        m = HistGradientBoostingRegressor(
            max_iter=1500, learning_rate=0.04, max_leaf_nodes=leaf, min_samples_leaf=msl,
            l2_regularization=l2, early_stopping=True, validation_fraction=0.12, random_state=0,
        ).fit(X[tr], y[tr])
        pv.append(m.predict(X[va]))
        pt.append(m.predict(X[te]))
    pv, pt = np.mean(pv, 0), np.mean(pt, 0)
    print(f"{tag:22s} val {np.abs(pv-y[va]).mean():.4f} test {np.abs(pt-y[te]).mean():.4f}", flush=True)
    return pv, pt


def main():
    cache = D.load_cache("cache/charts.npz")
    sp = np.load("cache/split.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]
    y = cache["y"].astype(np.float64)
    X81 = np.load("outputs/hgb_rich2/X.npy")
    diff = cache["diff"].astype(int)
    tier = np.eye(4)[diff]
    hgb(X81, y, tr, va, te, "81")
    hgb(np.concatenate([X81, tier], 1), y, tr, va, te, "81+tier")
    # per-tier models
    pv = np.zeros(len(va)); pt = np.zeros(len(te))
    for t in range(4):
        mtr = tr[diff[tr] == t]; mva = va[diff[va] == t]; mte = te[diff[te] == t]
        X = X81
        ms = []
        for leaf, msl, l2 in CONFIGS:
            ms.append(HistGradientBoostingRegressor(
                max_iter=1500, learning_rate=0.04, max_leaf_nodes=leaf, min_samples_leaf=msl,
                l2_regularization=l2, early_stopping=True, validation_fraction=0.12, random_state=0,
            ).fit(X[mtr], y[mtr]))
        if len(mva):
            pv[mva] = np.mean([m.predict(X[mva]) for m in ms], 0)
        if len(mte):
            pt[mte] = np.mean([m.predict(X[mte]) for m in ms], 0)
    print(f"{'per-tier models':22s} val {np.abs(pv-y[va]).mean():.4f} test {np.abs(pt-y[te]).mean():.4f}")
    for name, idx, pred in (("val", va, pv), ("test", te, pt)):
        for t, lab in enumerate(D.DIFFS):
            m = diff[idx] == t
            if m.any():
                print(f"  {name} {lab} n={m.sum():3d} mae {np.abs(pred[m]-y[idx][m]).mean():.3f}")


if __name__ == "__main__":
    main()

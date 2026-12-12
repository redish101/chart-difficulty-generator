
"""Tier-aware feature sets, blending with the transformer ensemble, k-fold bagging."""
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

CONFIGS = [(15, 10, 3.0), (15, 5, 1.0), (7, 20, 1.0), (7, 10, 1.0)]


def fit_set(X, y, tr, va, te):
    pv, pt = [], []
    for leaf, msl, l2 in CONFIGS:
        m = HistGradientBoostingRegressor(
            max_iter=1500, learning_rate=0.04, max_leaf_nodes=leaf, min_samples_leaf=msl,
            l2_regularization=l2, early_stopping=True, validation_fraction=0.12, random_state=0,
        ).fit(X[tr], y[tr])
        pv.append(m.predict(X[va]))
        pt.append(m.predict(X[te]))
    return np.mean(pv, 0), np.mean(pt, 0)


def main():
    cache = D.load_cache("cache/charts.npz")
    sp = np.load("cache/split.npz")
    tr, va, te = sp["train"], sp["val"], sp["test"]
    y = cache["y"].astype(np.float64)
    X81 = np.load("outputs/hgb_rich2/X.npy")
    X41 = X81[:, :41]
    Xt = np.eye(4)[cache["diff"].astype(int)]
    Xl = np.nan_to_num(np.load("outputs/exp/line_feats.npz")["X"], nan=0.0, posinf=0.0, neginf=0.0)
    ap = np.load("outputs/all_preds.npz")
    T_val = 0.75 * ap["fix42_val"] + 0.25 * ap["fix2024_val"]
    T_test = 0.75 * ap["fix42_test"] + 0.25 * ap["fix2024_test"]
    print(f"transformer 0.75/0.25: val {np.abs(T_val-y[va]).mean():.4f} test {np.abs(T_test-y[te]).mean():.4f}")

    cands = {
        "41+tier": np.concatenate([X41, Xt], 1),
        "81+tier": np.concatenate([X81, Xt], 1),
        "81+tier+7line": np.concatenate([X81, Xt, Xl[:, [18, 25, 27, 3, 4, 24, 22]]], 1),
        "81+34+tier": np.concatenate([X81, Xl, Xt], 1),
    }
    best = None
    for tag, X in cands.items():
        pv, pt = fit_set(X, y, tr, va, te)
        mv, mt = np.abs(pv - y[va]).mean(), np.abs(pt - y[te]).mean()
        print(f"HGB {tag:16s} val {mv:.4f} test {mt:.4f}", flush=True)
        if best is None or mv < best[0]:
            best = (mv, tag, pv, pt, X)
    _, tag, pv, pt, X = best
    print("best:", tag)
    # blend with the transformer
    for w in np.arange(0.0, 0.55, 0.1):
        bv, bt = w * T_val + (1 - w) * pv, w * T_test + (1 - w) * pt
        print(f"  blend w={w:.1f} val {np.abs(bv-y[va]).mean():.4f} test {np.abs(bt-y[te]).mean():.4f}")
    for t, lab in enumerate(D.DIFFS):
        m = cache["diff"][te] == t
        print(f"  test {lab} n={m.sum():3d} mae {np.abs(pt[m]-y[te][m]).mean():.3f}")
    np.savez("outputs/exp/tier_gbdt.npz", val_pred=pv, test_pred=pt, X=X)
    print("saved outputs/exp/tier_gbdt.npz")


if __name__ == "__main__":
    main()

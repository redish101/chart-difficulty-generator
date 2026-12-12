
"""Feature-subset and learner-family sweep on top of the 81 aggregates."""
import os
import sys

import numpy as np
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

CONFIGS = [(15, 10, 3.0), (7, 20, 1.0)]


def hgb(X, y, tr, va, te):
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
    Xl = np.nan_to_num(np.load("outputs/exp/line_feats.npz")["X"], nan=0.0, posinf=0.0, neginf=0.0)

    sets = {
        "81": [],
        "81+[18,25,27]": [18, 25, 27],
        "81+[18,25,27,24,22]": [18, 25, 27, 24, 22],
        "81+[18,25,27,3,4]": [18, 25, 27, 3, 4],
        "81+[18,25,27,3,4,24,22]": [18, 25, 27, 3, 4, 24, 22],
        "81+[18,25,27,3,4,22,24,32,20]": [18, 25, 27, 3, 4, 22, 24, 32, 20],
        "81+all34": list(range(34)),
    }
    for tag, idx in sets.items():
        X = np.concatenate([X81, Xl[:, idx]], 1) if idx else X81
        pv, pt = hgb(X, y, tr, va, te)
        print(f"HGB  {tag:34s} dims {X.shape[1]:3d} val {np.abs(pv-y[va]).mean():.4f} "
              f"test {np.abs(pt-y[te]).mean():.4f}", flush=True)

    Xb = np.concatenate([X81, Xl[:, [18, 25, 27, 3, 4, 24, 22]]], 1)
    for name, model in [
        ("ET 500 leaf2", ExtraTreesRegressor(n_estimators=600, min_samples_leaf=2, max_features=0.4, n_jobs=8, random_state=0)),
        ("RF 500 leaf2", RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.4, n_jobs=8, random_state=0)),
        ("KRR rbf", make_pipeline(StandardScaler(), KernelRidge(kernel="rbf", alpha=0.5, gamma=0.004))),
        ("MLP 256x2", make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=0.3,
                                                                  learning_rate_init=3e-3, max_iter=1200,
                                                                  early_stopping=True, n_iter_no_change=30,
                                                                  random_state=0))),
    ]:
        for tag, X in (("81", X81), ("81+7", Xb)):
            m = model.fit(X[tr], y[tr])
            print(f"{name:14s} {tag:5s} val {np.abs(m.predict(X[va])-y[va]).mean():.4f} "
                  f"test {np.abs(m.predict(X[te])-y[te]).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()

import json, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, "src")
import data as D
import features_extra as F

cache = D.load_cache("cache/charts.npz")
sp = np.load("cache/split.npz")
tr, va, te = sp["train"], sp["val"], sp["test"]
y = cache["y"].astype(np.float64)
notes, off, meta = cache["notes"], cache["offsets"], cache["meta"]

os.makedirs("outputs/exp", exist_ok=True)
if os.path.exists("outputs/exp/extra.npy"):
    XE = np.load("outputs/exp/extra.npy")
else:
    XE = np.stack([F.chart_extra(notes[off[i]:off[i + 1]], meta[i]) for i in range(len(y))]).astype(np.float32)
    np.save("outputs/exp/extra.npy", XE)
X81 = np.load("outputs/hgb_tuned/X.npy")
print("X81", X81.shape, "XE", XE.shape)

CONFIGS = [(15, 10, 3.0), (15, 5, 1.0), (7, 20, 1.0), (7, 10, 1.0)]


def run(X, tag, seeds=(0, 1)):
    PV, PT = [], []
    for seed in seeds:
        for leaf, msl, l2 in CONFIGS:
            m = HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.04, max_depth=None,
                max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=l2,
                early_stopping=True, validation_fraction=0.12, random_state=seed).fit(X[tr], y[tr])
            PV.append(m.predict(X[va])); PT.append(m.predict(X[te]))
    pv, pt = np.mean(PV, 0), np.mean(PT, 0)
    print(f"{tag}: val {np.abs(pv-y[va]).mean():.4f} test {np.abs(pt-y[te]).mean():.4f}", flush=True)
    return pv, pt

run(X81, "81")
run(np.hstack([X81, XE]), "81+extra")
pd_ = np.load("outputs/hgb_tuned/preds.npz")
print("ref hgb_tuned: val %.4f test %.4f" % (np.abs(pd_["val_pred"]-pd_["y_val"]).mean(), np.abs(pd_["test_pred"]-pd_["y_test"]).mean()))

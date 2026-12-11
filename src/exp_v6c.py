import sys, numpy as np
sys.path.insert(0, "src")
import data as D, inference as INF
from evaluate import load_model
from sklearn.ensemble import HistGradientBoostingRegressor

cache = D.load_cache("cache/charts.npz")
sp = np.load("cache/split.npz")
tr, va, te = sp["train"], sp["val"], sp["test"]
y = cache["y"].astype(np.float64)
X81 = np.load("outputs/hgb_tuned/X.npy")
XE = np.load("outputs/exp/extra.npy")

def net_pred(ckpt, idx):
    net, ck = load_model(ckpt, "cpu")
    out = INF.predict_charts(net, cache, idx, (ck["glob_mean"], ck["glob_std"]),
                             window=ck["args"]["window"], stride=ck["args"]["stride"])
    return out["mean"] * float(ck["y_std"]) + float(ck["y_mean"])

for idx, names in ((va, "val"), (te, "test")):
    p = 0.75 * net_pred("outputs/fix42/best.pt", idx) + 0.25 * net_pred("outputs/fix2024/best.pt", idx)
    np.save(f"outputs/exp/tnet_{names}.npy", p)
tnet_v, tnet_t = np.load("outputs/exp/tnet_val.npy"), np.load("outputs/exp/tnet_test.npy")

CONFIGS = [(15, 10, 3.0), (15, 5, 1.0), (7, 20, 1.0), (7, 10, 1.0)]
def family(name, X):
    PV, PT = [], []
    for leaf, msl, l2 in CONFIGS:
        m = HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.04, max_depth=None,
            max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=l2,
            early_stopping=True, validation_fraction=0.12, random_state=0).fit(X[tr], y[tr])
        PV.append(m.predict(X[va])); PT.append(m.predict(X[te]))
    pv, pt = np.mean(PV, 0), np.mean(PT, 0)
    np.savez(f"outputs/exp/{name}.npz", val=pv, test=pt)
    print("%s: val %.4f test %.4f" % (name, np.abs(pv-y[va]).mean(), np.abs(pt-y[te]).mean()), flush=True)
    return pv, pt

g1v, g1t = family("g81", X81)
g2v, g2t = family("gextra", np.hstack([X81, XE]))

for name, gv, gt in (("A 81", g1v, g1t), ("B extra", g2v, g2t),
                     ("C mix", 0.5*(g1v+g2v), 0.5*(g1t+g2t))):
    bv, bt = 0.4*tnet_v + 0.6*gv, 0.4*tnet_t + 0.6*gt
    print("blend %s: val %.4f test %.4f rmse %.4f" % (name, np.abs(bv-y[va]).mean(),
          np.abs(bt-y[te]).mean(), np.sqrt(((bt-y[te])**2).mean())), flush=True)
    np.savez(f"outputs/exp/blend_{name.split()[0]}.npz", val=bv, test=bt)

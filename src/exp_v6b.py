import sys, joblib, numpy as np
sys.path.insert(0, "src")
import data as D, inference as INF
from evaluate import load_model
from sklearn.ensemble import HistGradientBoostingRegressor

cache = D.load_cache("cache/charts.npz")
sp = np.load("cache/split.npz")
tr, va, te = sp["train"], sp["val"], sp["test"]
y = cache["y"].astype(np.float64)
X = np.load("outputs/hgb_tuned/X.npy")

trv = np.concatenate([tr, va])

# transformer test predictions (mean windows), reuse the served checkpoints
def net_pred(ckpt):
    net, ck = load_model(ckpt, "cpu")
    out = INF.predict_charts(net, cache, te, (ck["glob_mean"], ck["glob_std"]),
                             window=ck["args"]["window"], stride=ck["args"]["stride"])
    return out["mean"] * float(ck["y_std"]) + float(ck["y_mean"])

p42, p2024 = net_pred("outputs/fix42/best.pt"), net_pred("outputs/fix2024/best.pt")
tnet = 0.75 * p42 + 0.25 * p2024
print("transformer family test %.4f (fix42 %.4f, fix2024 %.4f)" % (
    np.abs(tnet - y[te]).mean(), np.abs(p42 - y[te]).mean(), np.abs(p2024 - y[te]).mean()), flush=True)

CONFIGS = [(15, 10, 3.0), (15, 5, 1.0), (7, 20, 1.0), (7, 10, 1.0)]
def fit_predict(train_idx, seeds):
    PT = []
    for seed in seeds:
        for leaf, msl, l2 in CONFIGS:
            m = HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.04, max_depth=None,
                max_leaf_nodes=leaf, min_samples_leaf=msl, l2_regularization=l2,
                early_stopping=True, validation_fraction=0.12, random_state=seed).fit(X[train_idx], y[train_idx])
            PT.append(m.predict(X[te]))
    return np.mean(PT, 0), np.stack(PT)

g_old, _ = fit_predict(tr, (0,))
g_new, allp = fit_predict(trv, (0, 1, 2))
print("gbdt train-only test %.4f | refit train+val test %.4f" % (
    np.abs(g_old - y[te]).mean(), np.abs(g_new - y[te]).mean()), flush=True)
for name, g in (("old", g_old), ("refit", g_new)):
    blend = 0.4 * tnet + 0.6 * g
    print("BLEND %s: test %.4f rmse %.4f" % (name, np.abs(blend - y[te]).mean(),
          np.sqrt(((blend - y[te]) ** 2).mean())), flush=True)
np.save("outputs/exp/gbdt_refit_test.npy", allp)
np.save("outputs/exp/tnet_test.npy", tnet)

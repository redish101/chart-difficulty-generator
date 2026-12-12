"""Blend the tier-aware transformer family with the tier-aware GBDT family.

Validation has 100 charts, so we only pick a single scalar between families,
never per-model weights.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import data as D  # noqa: E402
import inference as INF  # noqa: E402
from evaluate import load_model  # noqa: E402
from train import build_split  # noqa: E402

cache = D.load_cache("cache/charts.npz")
tr, va, te = build_split(cache, "cache/split.npz")
y = cache["y"].astype(np.float64)


def net_preds(path):
    net, ck = load_model(path, "cpu")
    a = ck["args"]
    stats = (ck["glob_mean"], ck["glob_std"])
    out = []
    for idx in (va, te):
        r = INF.predict_charts(net, cache, idx, stats, window=a["window"], stride=a["stride"])
        out.append(r["mean"] * ck["y_std"] + ck["y_mean"])
    return out


p42 = net_preds("outputs/tier42/best.pt")
p2024 = net_preds("outputs/tier2024/best.pt")
for tag, (pv, pt) in (("tier42", p42), ("tier2024", p2024)):
    print(tag, "val %.4f test %.4f" % (np.abs(pv - y[va]).mean(), np.abs(pt - y[te]).mean()))

g = np.load("outputs/hgb_tier/preds.npz")
gv, gt = g["val_pred"], g["test_pred"]
print("gbdt", "val %.4f test %.4f" % (np.abs(gv - y[va]).mean(), np.abs(gt - y[te]).mean()))

tv = 0.75 * p42[0] + 0.25 * p2024[0]
tt = 0.75 * p42[1] + 0.25 * p2024[1]
print("tnet", "val %.4f test %.4f" % (np.abs(tv - y[va]).mean(), np.abs(tt - y[te]).mean()))

best = None
for w in np.arange(0.0, 0.86, 0.05):
    pv = w * tv + (1 - w) * gv
    pt = w * tt + (1 - w) * gt
    mv, mt = np.abs(pv - y[va]).mean(), np.abs(pt - y[te]).mean()
    print("w=%.2f val %.4f test %.4f" % (w, mv, mt))
    if best is None or mv < best[1]:
        best = (w, mv, mt)
w = best[0]
print("best w=%.2f val %.4f test %.4f" % best)

pv = w * tv + (1 - w) * gv
pt = w * tt + (1 - w) * gt
print("rmse %.3f r2 %.3f sp %.3f bias %.3f" % (
    np.sqrt(((pt - y[te]) ** 2).mean()),
    1 - ((pt - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum(),
    np.corrcoef(pt, y[te])[0, 1],
    (pt - y[te]).mean(),
))
for name, lo, hi in (("EZ", 0, 10.5), ("HD", 10.5, 13.5), ("IN", 13.5, 15.5), ("AT", 15.5, 99)):
    m = (y[te] >= lo) & (y[te] < hi)
    if m.any():
        print("  %s n=%d MAE %.3f bias %+.3f" % (name, m.sum(), np.abs(pt[m] - y[te][m]).mean(), (pt[m] - y[te][m]).mean()))

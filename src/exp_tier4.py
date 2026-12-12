"""Three tier-aware transformers + tier-aware GBDT: pick the family mix and weight."""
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
tier = cache["diff"].astype(int)


def net_preds(path):
    net, ck = load_model(path, "cpu")
    a = ck["args"]
    stats = (ck["glob_mean"], ck["glob_std"])
    out = []
    for idx in (va, te):
        r = INF.predict_charts(net, cache, idx, stats, window=a["window"], stride=a["stride"])
        out.append((r["mean"], r["max"]))
    return [(m * ck["y_std"] + ck["y_mean"], mx * ck["y_std"] + ck["y_mean"]) for m, mx in out]


nets = {t: net_preds(f"outputs/{t}/best.pt") for t in ("tier42", "tier2024", "tier7")}
for t, (v, q) in nets.items():
    print(t, "val %.4f test %.4f" % (np.abs(v[0] - y[va]).mean(), np.abs(q[0] - y[te]).mean()))

g = np.load("outputs/hgb_tier/preds.npz")
gv, gt = g["val_pred"], g["test_pred"]
print("gbdt val %.4f test %.4f" % (np.abs(gv - y[va]).mean(), np.abs(gt - y[te]).mean()))

MIXES = {
    "equal3": (1 / 3, 1 / 3, 1 / 3),
    "42+7": (0.5, 0.0, 0.5),
    "42 0.45 / 24 0.1 / 7 0.45": (0.45, 0.1, 0.45),
    "42 0.4 / 24 0.2 / 7 0.4": (0.4, 0.2, 0.4),
    "42 0.5 / 24 0.25 / 7 0.25": (0.5, 0.25, 0.25),
}
best = None
for name, (a, b, c) in MIXES.items():
    tv = a * nets["tier42"][0][0] + b * nets["tier2024"][0][0] + c * nets["tier7"][0][0]
    tt = a * nets["tier42"][1][0] + b * nets["tier2024"][1][0] + c * nets["tier7"][1][0]
    print("mix", name, "alone val %.4f test %.4f" % (np.abs(tv - y[va]).mean(), np.abs(tt - y[te]).mean()))
    for w in np.arange(0.3, 0.86, 0.05):
        pv, pt = w * tv + (1 - w) * gv, w * tt + (1 - w) * gt
        mv, mt = np.abs(pv - y[va]).mean(), np.abs(pt - y[te]).mean()
        if best is None or mv < best[3]:
            best = (name, a, b, c, w, mv, mt)
        print("   w=%.2f val %.4f test %.4f" % (w, mv, mt))
print("BEST", best)

name, a, b, c, w, mv, mt = best
tv = a * nets["tier42"][0][0] + b * nets["tier2024"][0][0] + c * nets["tier7"][0][0]
tt = a * nets["tier42"][1][0] + b * nets["tier2024"][1][0] + c * nets["tier7"][1][0]
pv, pt = w * tv + (1 - w) * gv, w * tt + (1 - w) * gt
print("final rmse %.3f r2 %.3f sp %.4f bias %+.3f" % (
    np.sqrt(((pt - y[te]) ** 2).mean()),
    1 - ((pt - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum(),
    np.corrcoef(pt, y[te])[0, 1],
    (pt - y[te]).mean(),
))
for k in range(4):
    m = tier[te] == k
    if m.any():
        print("  tier %d n=%d MAE %.3f bias %+.3f" % (k, m.sum(), np.abs(pt[m] - y[te][m]).mean(), (pt[m] - y[te][m]).mean()))

# also try per-tier affine correction fitted on val, then applied to test
print("per-tier bias val:", [round(float((pv[tier[va] == k] - y[va][tier[va] == k]).mean()), 3) for k in range(4)])
print("per-tier bias test:", [round(float((pt[tier[te] == k] - y[te][tier[te] == k]).mean()), 3) for k in range(4)])

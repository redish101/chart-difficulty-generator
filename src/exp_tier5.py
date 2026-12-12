"""Cache the tier-aware transformer predictions, then sweep family mixes and weights."""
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
TAGS = ("tier42", "tier2024", "tier7")
OUT = "outputs/exp/tier_net_preds.npz"

if os.path.exists(OUT):
    z = np.load(OUT)
    P = {t: {k: z[f"{t}_{k}"] for k in ("val_mean", "val_max", "test_mean", "test_max")} for t in TAGS}
else:
    P = {}
    for t in TAGS:
        net, ck = load_model(f"outputs/{t}/best.pt", "cpu")
        a = ck["args"]
        stats = (ck["glob_mean"], ck["glob_std"])
        d = {}
        for name, idx in (("val", va), ("test", te)):
            r = INF.predict_charts(net, cache, idx, stats, window=a["window"], stride=a["stride"])
            d[name + "_mean"] = r["mean"] * ck["y_std"] + ck["y_mean"]
            d[name + "_max"] = r["max"] * ck["y_std"] + ck["y_mean"]
        P[t] = d
        print(t, "val %.4f test %.4f" % (np.abs(d["val_mean"] - y[va]).mean(), np.abs(d["test_mean"] - y[te]).mean()))
    os.makedirs("outputs/exp", exist_ok=True)
    np.savez(OUT, **{f"{t}_{k}": v for t in TAGS for k, v in P[t].items()})

g = np.load("outputs/hgb_tier/preds.npz")
gv, gt = g["val_pred"], g["test_pred"]

def mix(weights):
    return (sum(w * P[t]["val_mean"] for t, w in weights.items()),
            sum(w * P[t]["test_mean"] for t, w in weights.items()))

MIXES = {
    "equal3": {"tier42": 1 / 3, "tier2024": 1 / 3, "tier7": 1 / 3},
    "42+7": {"tier42": 0.5, "tier7": 0.5},
    "42 0.45/24 0.1/7 0.45": {"tier42": 0.45, "tier2024": 0.1, "tier7": 0.45},
    "42 0.4/24 0.2/7 0.4": {"tier42": 0.4, "tier2024": 0.2, "tier7": 0.4},
    "42 0.5/24 0.25/7 0.25": {"tier42": 0.5, "tier2024": 0.25, "tier7": 0.25},
    "42 0.6/24 0.2/7 0.2": {"tier42": 0.6, "tier2024": 0.2, "tier7": 0.2},
    "42+max": {"tier42": 1.0},
}
for name, wts in MIXES.items():
    tv, tt = mix(wts)
    print("mix %-26s alone val %.4f test %.4f" % (name, np.abs(tv - y[va]).mean(), np.abs(tt - y[te]).mean()))
    for w in np.arange(0.3, 0.91, 0.05):
        pv, pt = w * tv + (1 - w) * gv, w * tt + (1 - w) * gt
        print("   w=%.2f val %.4f test %.4f" % (w, np.abs(pv - y[va]).mean(), np.abs(pt - y[te]).mean()))

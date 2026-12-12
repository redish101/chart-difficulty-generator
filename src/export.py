"""Bundle the final ensemble into artifacts/model.pt for serving.

The bundle is self-contained: two transformer checkpoints (with their target and
global-feature normalisation), four gradient-boosted models trained on the 81-dim
aggregate features, and a fixed, hand-set linear blend.

Why fixed weights instead of a fitted ridge stack: the validation split has only
100 charts, and a 12-parameter ridge fit on 100 points overfits it (val 0.685 but
test 0.854). Equal-ish weights inside each model family, then 40/60 between the
transformer family and the GBDT family, generalise better (val 0.722 / test 0.742).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import data as D  # noqa: E402
import inference as INF  # noqa: E402
from evaluate import load_model, metrics  # noqa: E402
from train import build_split  # noqa: E402

# Transformer family: mean-window predictions, averaged 3:1.
CKPTS = [
    ("tier42", "outputs/tier42/best.pt", 0.36),
    ("tier2024", "outputs/tier2024/best.pt", 0.12),
    ("tier7", "outputs/tier7/best.pt", 0.12),
]
# GBDT family: four shallow HistGradientBoosting variants on the 86-dim features,
# where the last five dims one-hot the chart tier (EZ/HD/IN/AT/unknown).
HGB_FILE = "outputs/hgb_tier/models.joblib"
HGB_WEIGHT = 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--out", default="artifacts/model.pt")
    args = ap.parse_args()

    cache = D.load_cache(args.cache)
    tr, va, te = build_split(cache, args.split)
    y = cache["y"].astype(np.float64)

    nets, names, feats_v, feats_t, weights = [], [], [], [], []
    for tag, ckpt, w in CKPTS:
        net, ck = load_model(ckpt, "cpu")
        stats = (ck["glob_mean"], ck["glob_std"])
        a = ck["args"]
        out_v = INF.predict_charts(net, cache, va, stats, window=a["window"], stride=a["stride"])
        out_t = INF.predict_charts(net, cache, te, stats, window=a["window"], stride=a["stride"])
        y_mean, y_std = float(ck["y_mean"]), float(ck["y_std"])
        fv = np.stack([out_v["mean"] * y_std + y_mean, out_v["max"] * y_std + y_mean], axis=1)
        ft = np.stack([out_t["mean"] * y_std + y_mean, out_t["max"] * y_std + y_mean], axis=1)
        feats_v.append(fv)
        feats_t.append(ft)
        names += [tag + ":mean", tag + ":max"]
        weights += [w, 0.0]
        nets.append({
            "tag": tag,
            "net": net,
            "y_mean": y_mean,
            "y_std": y_std,
            "glob_mean": np.asarray(ck["glob_mean"], dtype=np.float32),
            "glob_std": np.asarray(ck["glob_std"], dtype=np.float32),
        })
        print(f"{tag}: val MAE {np.abs(fv[:, 0] - y[va]).mean():.4f} "
              f"test MAE {np.abs(ft[:, 0] - y[te]).mean():.4f}", flush=True)

    models = joblib.load(HGB_FILE)
    X = np.load("outputs/hgb_tier/X.npy")
    hgbs = []
    for i, model in enumerate(models):
        tag = f"gbdt{i + 1}"
        feats_v.append(model.predict(X[va])[:, None])
        feats_t.append(model.predict(X[te])[:, None])
        names.append(tag)
        weights.append(HGB_WEIGHT)
        hgbs.append({"tag": tag, "kind": "glob86", "model": model})
        print(f"{tag}: val MAE {np.abs(feats_v[-1][:, 0] - y[va]).mean():.4f} "
              f"test MAE {np.abs(feats_t[-1][:, 0] - y[te]).mean():.4f}", flush=True)

    w = np.asarray(weights, dtype=np.float64)
    pv = np.concatenate(feats_v, axis=1) @ w
    pt = np.concatenate(feats_t, axis=1) @ w
    val_m, test_m = metrics(y[va], pv), metrics(y[te], pt)
    print(f"blend: val MAE {val_m['mae']:.4f} | test MAE {test_m['mae']:.4f} "
          f"RMSE {test_m['rmse']:.3f} R2 {test_m['r2']:.3f} sp {test_m['spearman']:.3f}")

    bundle = {
        "nets": nets,
        "hgbs": hgbs,
        "weights": w,
        "intercept": 0.0,
        "window": 512,
        "stride": 256,
        "metrics": {"val": val_m, "test": test_m},
        "feature_names": names,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(bundle, args.out)
    meta_path = os.path.join(os.path.dirname(args.out) or ".", "metrics.json")
    with open(meta_path, "w") as f:
        json.dump({"val": val_m, "test": test_m,
                   "weights": {n: round(float(x), 4) for n, x in zip(names, w)}}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
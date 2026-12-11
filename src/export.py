"""Bundle the final ensemble into artifacts/model.pt for serving.

The bundle is self-contained: three transformer checkpoints (with their target and
global-feature normalisation), the two gradient-boosted models, and the ridge stack
weights fitted on the validation split. src/predictor.py and server/app.py load only
this file.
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

CKPTS = ["outputs/v2a/best.pt", "outputs/seed42/best.pt", "outputs/seed7/best.pt"]
HGBS = [
    ("hgb41", "outputs/hgb_rich/model.joblib", "outputs/hgb_rich/preds.npz"),
    ("hgb81", "outputs/hgb_rich2/model.joblib", "outputs/hgb_rich2/preds.npz"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--out", default="artifacts/model.pt")
    ap.add_argument("--ckpt", nargs="+", default=CKPTS)
    args = ap.parse_args()

    cache = D.load_cache(args.cache)
    tr, va, te = build_split(cache, args.split)
    y = cache["y"].astype(np.float64)

    nets, names, Xva, Xte = [], [], [], []
    for ckpt in args.ckpt:
        net, ck = load_model(ckpt, "cpu")
        tag = os.path.basename(os.path.dirname(ckpt))
        stats = (ck["glob_mean"], ck["glob_std"])
        a = ck["args"]
        out_v = INF.predict_charts(net, cache, va, stats, window=a["window"], stride=a["stride"])
        out_t = INF.predict_charts(net, cache, te, stats, window=a["window"], stride=a["stride"])
        y_mean, y_std = float(ck["y_mean"]), float(ck["y_std"])
        fv = np.stack([out_v["mean"] * y_std + y_mean, out_v["max"] * y_std + y_mean], axis=1)
        ft = np.stack([out_t["mean"] * y_std + y_mean, out_t["max"] * y_std + y_mean], axis=1)
        Xva.append(fv)
        Xte.append(ft)
        names += [tag + ":mean", tag + ":max"]
        nets.append({
            "tag": tag,
            "net": net,
            "y_mean": y_mean,
            "y_std": y_std,
            "glob_mean": np.asarray(ck["glob_mean"], dtype=np.float32),
            "glob_std": np.asarray(ck["glob_std"], dtype=np.float32),
        })
        val_mae = float(np.abs(fv[:, 0] - y[va]).mean())
        test_mae = float(np.abs(ft[:, 0] - y[te]).mean())
        print(f"{tag}: val MAE {val_mae:.4f} test MAE {test_mae:.4f}", flush=True)

    hgbs = []
    for name, model_path, preds_path in HGBS:
        model = joblib.load(model_path)
        preds = np.load(preds_path)
        Xva.append(preds["val_pred"][:, None])
        Xte.append(preds["test_pred"][:, None])
        names.append(name)
        hgbs.append({"tag": name, "kind": "glob41" if name.endswith("41") else "glob81", "model": model})

    Xva = np.concatenate(Xva, axis=1)
    Xte = np.concatenate(Xte, axis=1)

    from sklearn.linear_model import Ridge

    reg = Ridge(alpha=1.0, positive=True, fit_intercept=True)
    reg.fit(Xva, y[va])
    pv, pt = reg.predict(Xva), reg.predict(Xte)
    val_m, test_m = metrics(y[va], pv), metrics(y[te], pt)
    weights = {n: round(float(w), 4) for n, w in zip(names, reg.coef_)}
    print(f"stack: val MAE {val_m['mae']:.4f} | test MAE {test_m['mae']:.4f} "
          f"RMSE {test_m['rmse']:.3f} R2 {test_m['r2']:.3f} sp {test_m['spearman']:.3f}")
    print("weights", weights)

    bundle = {
        "nets": nets,
        "hgbs": hgbs,
        "weights": reg.coef_.astype(np.float64),
        "intercept": float(reg.intercept_),
        "window": 512,
        "stride": 256,
        "metrics": {"val": val_m, "test": test_m},
        "feature_names": names,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(bundle, args.out)
    meta_path = os.path.join(os.path.dirname(args.out) or ".", "metrics.json")
    with open(meta_path, "w") as f:
        json.dump({"val": val_m, "test": test_m, "weights": weights,
                   "intercept": round(float(reg.intercept_), 4)}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

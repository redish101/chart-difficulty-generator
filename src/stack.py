"""Stack per-model predictions (window-mean and hardest-window) with a ridge blend.

Fitting on the 100-chart validation split with non-negative weights is far more
stable than hand-picking a single seed, and it lets old (weaker) checkpoints
contribute instead of being dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_VENDOR = os.path.join(os.path.dirname(_HERE), "vendor")
if os.path.isdir(_VENDOR):
    sys.path.insert(0, _VENDOR)

import data as D
import inference as INF
import torch
from evaluate import load_model, metrics
from train import build_split


def model_feats(ckpt_path: str, cache, indices, device: str):
    net, ck = load_model(ckpt_path, device)
    a = ck["args"]
    stats = (ck["glob_mean"], ck["glob_std"])
    agg = (ck["agg_mean"], ck["agg_std"]) if "agg_mean" in ck else None
    out = INF.predict_charts(
        net,
        cache,
        indices,
        stats,
        window=a["window"],
        stride=a["stride"],
        device=device,
        agg_stats=agg,
    )
    y_mean, y_std = ck["y_mean"], ck["y_std"]
    return np.stack([out["mean"] * y_std + y_mean, out["max"] * y_std + y_mean], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--baseline", default="outputs/baseline/baseline_preds.npz")
    ap.add_argument("--extra", nargs="*", default=[], help="extra npz files with val_pred/test_pred")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    cache = D.load_cache(args.cache)
    tr, va, te = build_split(cache, args.split)
    y = cache["y"].astype(np.float64)

    Xva, Xte, names = [], [], []
    for c in args.ckpt:
        fv = model_feats(c, cache, va, device)
        ft = model_feats(c, cache, te, device)
        Xva.append(fv)
        Xte.append(ft)
        names += [os.path.basename(os.path.dirname(c)) + ":mean", os.path.basename(os.path.dirname(c)) + ":max"]
        print(f"{c}: val mean MAE {np.abs(fv[:,0]-y[va]).mean():.4f} max MAE {np.abs(fv[:,1]-y[va]).mean():.4f}", flush=True)
        print(f"{c}: test mean MAE {np.abs(ft[:,0]-y[te]).mean():.4f} max MAE {np.abs(ft[:,1]-y[te]).mean():.4f}", flush=True)

    for tag, path in [("hgb25", args.baseline), *[(os.path.basename(os.path.dirname(p)), p) for p in args.extra]]:
        if path and os.path.exists(path):
            b = np.load(path)
            Xva.append(b["val_pred"][:, None])
            Xte.append(b["test_pred"][:, None])
            names.append(tag)

    Xva = np.concatenate(Xva, axis=1)
    Xte = np.concatenate(Xte, axis=1)

    from sklearn.linear_model import Ridge

    res = {}
    # unweighted reference: mean of the window-mean columns
    means_va = Xva[:, 0::2][:, : len(args.ckpt)]
    means_te = Xte[:, 0::2][:, : len(args.ckpt)]
    res["equal_mean"] = {
        "val": metrics(y[va], means_va.mean(1)),
        "test": metrics(y[te], means_te.mean(1)),
    }

    reg = Ridge(alpha=args.alpha, positive=True, fit_intercept=True)
    reg.fit(Xva, y[va])
    pv, pt = reg.predict(Xva), reg.predict(Xte)
    res["stack"] = {"val": metrics(y[va], pv), "test": metrics(y[te], pt)}
    res["weights"] = {n: round(float(w), 4) for n, w in zip(names, reg.coef_)}
    res["intercept"] = round(float(reg.intercept_), 4)

    for k, v in res.items():
        if isinstance(v, dict) and "test" in v:
            print(
                f"{k:10s} val MAE {v['val']['mae']:.4f} | test MAE {v['test']['mae']:.4f} "
                f"RMSE {v['test']['rmse']:.3f} R2 {v['test']['r2']:.3f} sp {v['test']['spearman']:.3f}",
                flush=True,
            )
    print("weights", res["weights"], flush=True)

    with open(os.path.join(args.out, "stack.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez(
        os.path.join(args.out, "stack_preds.npz"),
        val=pv,
        test=pt,
        y_val=y[va],
        y_test=y[te],
        diff_val=cache["diff"][va],
        diff_test=cache["diff"][te],
        names=np.array(names),
    )
    print("wrote", os.path.join(args.out, "stack.json"), flush=True)


if __name__ == "__main__":
    main()

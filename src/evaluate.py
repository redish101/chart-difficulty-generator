"""Evaluate one or more checkpoints on the held-out test split.

Reports MAE / RMSE / R^2 / Spearman overall and per difficulty, writes a
predictions CSV, metrics JSON and (if matplotlib is importable) plots.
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
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(_HERE), "cache", "mpl"))

import data as D
import inference as INF
import model as M
import torch
from train import build_split

DIFF_NAMES = list(D.DIFFS)


from model import DimSlice  # noqa: E402  (re-exported for callers)


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    if a.get("arch") == "v2":
        net = M.ChartTransformerV2(
            d=a["d"],
            layers=a["layers"],
            heads=a["heads"],
            ffn=a["d"] * 4,
            dropout=0.0,
            n_cont=a.get("n_cont", D.N_CONT),
            n_global=a.get("n_global", 8),
            n_agg=a.get("n_agg", 81),
            max_len=a["window"],
            n_stat=a.get("n_stat", 4),
            wide=a.get("wide", 128),
        )
    else:
        net = M.ChartTransformer(
            d=a["d"],
            layers=a["layers"],
            heads=a["heads"],
            ffn=a["d"] * 4,
            dropout=0.0,
            n_cont=a.get("n_cont", 6),
            n_global=a.get("n_global", 8),
            max_len=a["window"],
        )
    net.load_state_dict(ck["state_dict"])
    net.to(device).eval()
    # Checkpoints trained before the feature upgrade expect fewer cont/global
    # columns; the extra columns are strict additions, so slicing recovers exactly
    # the inputs those models were trained on.
    if a.get("n_cont", 6) != D.N_CONT or a.get("n_global", 8) != D.N_GLOBAL:
        net = DimSlice(net, a.get("n_cont", 6), a.get("n_global", 8))
    return net, ck


def stats_of(ck: dict):
    glob = (ck["glob_mean"], ck["glob_std"])
    agg = (ck["agg_mean"], ck["agg_std"]) if "agg_mean" in ck else None
    return glob, agg


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    err = p - y
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": float(1 - (err**2).sum() / ((y - y.mean()) ** 2).sum()),
        "spearman": float(spearmanr(p, y).correlation),
        "pearson": float(np.corrcoef(p, y)[0, 1]),
        "bias": float(err.mean()),
        "n": int(len(y)),
    }


def plot_all(out_dir, y, pred, diff, hist, per_diff):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as e:  # pragma: no cover
        print(f"matplotlib unavailable, skipping plots: {e}")
        return

    colors = {0: "#4C9F70", 1: "#2D7DD2", 2: "#EE8434", 3: "#C3423F"}
    fig, ax = plt.subplots(figsize=(6, 6))
    for d, name in enumerate(DIFF_NAMES):
        m = diff == d
        if m.sum():
            ax.scatter(y[m], pred[m], s=22, alpha=0.75, label=f"{name} (n={m.sum()})", color=colors[d])
    lo, hi = 0, 19
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("true difficulty (定数)")
    ax.set_ylabel("predicted difficulty")
    ax.set_title("Predicted vs true chart difficulty (test split)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scatter.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(pred - y, bins=30, color="#2D7DD2", alpha=0.85)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("prediction error")
    ax.set_ylabel("charts")
    ax.set_title(f"Residuals (mean {np.mean(pred-y):+.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "residuals.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = [n for n in DIFF_NAMES if n in per_diff]
    vals = [per_diff[n]["mae"] for n in names]
    cnts = [per_diff[n]["n"] for n in names]
    ax.bar(names, vals, color=[colors[DIFF_NAMES.index(n)] for n in names])
    for i, (v, c) in enumerate(zip(vals, cnts)):
        ax.text(i, v + 0.02, f"{v:.2f}\n(n={c})", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("MAE")
    ax.set_title("MAE by difficulty")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mae_by_difficulty.png"), dpi=150)
    plt.close(fig)

    if hist:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for name, h in hist.items():
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [r["raw_mae"] for r in h], label=f"{name} raw")
            ax.plot(ep, [r["ema_mae"] for r in h], ls="--", label=f"{name} ema")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val MAE")
        ax.set_title("Training curves")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = args.device if args.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")

    cache = D.load_cache(args.cache)
    tr, va, te = build_split(cache, args.split)
    y_all = cache["y"].astype(np.float64)

    preds_mean, preds_max = [], []
    for ckpt in args.ckpt:
        net, ck = load_model(ckpt, device)
        gs, ags = stats_of(ck)
        res = INF.predict_charts(
            net,
            cache,
            te,
            gs,
            window=ck["args"]["window"],
            stride=args.stride,
            device=device,
            agg_stats=ags,
        )
        preds_mean.append(res["mean"] * ck["y_std"] + ck["y_mean"])
        preds_max.append(res["max"] * ck["y_std"] + ck["y_mean"])
        print(f"{ckpt}: val_mae(train-time)={ck['val_mae']:.4f} epoch={ck['epoch']}")

    pm = np.mean(preds_mean, axis=0)
    px = np.mean(preds_max, axis=0)
    y = y_all[te]
    diff = cache["diff"][te]
    names = cache["name"][te]

    out = {"test": {}, "per_model": []}
    out["test"]["ensemble_mean"] = metrics(y, pm)
    out["test"]["ensemble_max"] = metrics(y, px)
    out["test"]["single_first"] = metrics(y, preds_mean[0])
    for i, p in enumerate(preds_mean):
        out["per_model"].append({"ckpt": args.ckpt[i], "test_mae": float(np.abs(p - y).mean())})

    per_diff = {}
    for d, name in enumerate(DIFF_NAMES):
        m = diff == d
        if m.sum():
            per_diff[name] = metrics(y[m], pm[m])
    out["per_difficulty"] = per_diff

    # error vs chart length
    n_notes = np.array([len(range(0)) for _ in range(0)])
    lens = np.array([cache["offsets"][c + 1] - cache["offsets"][c] for c in te])
    bins = [(0, 300), (300, 600), (600, 900), (900, 5000)]
    by_len = {}
    for lo, hi in bins:
        m = (lens >= lo) & (lens < hi)
        if m.sum():
            by_len[f"{lo}-{hi}"] = metrics(y[m], pm[m])
    out["per_length"] = by_len

    base_path = os.path.join(args.out, "baseline", "metrics.json")
    if os.path.exists(base_path):
        with open(base_path) as f:
            out["baseline"] = json.load(f)

    # Optional stacking: fit a single blend weight on the validation split
    # between the transformer ensemble and the HGB baseline.
    bp = os.path.join(args.out, "baseline", "baseline_preds.npz")
    if os.path.exists(bp) and len(args.ckpt) > 0:
        bz = np.load(bp)
        net, ck = load_model(args.ckpt[0], device)
        gs, ags = stats_of(ck)
        vp = INF.predict_charts(
            net,
            cache,
            va,
            gs,
            window=ck["args"]["window"],
            stride=args.stride,
            device=device,
            agg_stats=ags,
        )["mean"]
        vp = vp * ck["y_std"] + ck["y_mean"]
        best_w, best_m = 1.0, np.abs(vp - y_all[va]).mean()
        for w in np.linspace(0, 1, 21):
            m_ = np.abs(w * vp + (1 - w) * bz["val_pred"] - y_all[va]).mean()
            if m_ < best_m:
                best_w, best_m = float(w), float(m_)
        blended = best_w * pm + (1 - best_w) * bz["test_pred"]
        out["blend"] = {
            "weight_transformer": best_w,
            "val_mae": float(best_m),
            "test": metrics(y, blended),
        }
        print(f"blend: w={best_w:.2f} val MAE {best_m:.4f} test MAE {out['blend']['test']['mae']:.4f}")

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    import csv

    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chart", "difficulty_label", "n_notes", "y_true", "pred", "err", "abs_err"])
        for n, d, ln, yt, p in zip(names, diff, lens, y, pm):
            w.writerow([n, DIFF_NAMES[d], ln, f"{yt:.1f}", f"{p:.3f}", f"{p-yt:+.3f}", f"{abs(p-yt):.3f}"])

    hist = {}
    for ckpt in args.ckpt:
        p = os.path.join(os.path.dirname(ckpt), "train_meta.json")
        if os.path.exists(p):
            with open(p) as f:
                hist[os.path.basename(os.path.dirname(ckpt))] = json.load(f)["history"]
    plot_all(args.out, y, pm, diff, hist, per_diff)

    print(json.dumps({k: v for k, v in out["test"].items()}, indent=2))
    if "baseline" in out:
        print("baseline test MAE:", out["baseline"].get("test", {}).get("mae"))


if __name__ == "__main__":
    main()

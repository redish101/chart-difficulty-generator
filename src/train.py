"""Train the chart difficulty transformer.

Usage:
    python src/train.py --seed 42 --out outputs/seed42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data as D
import dataset as DS
import inference as INF
import model as M
from torch.utils.data import DataLoader


def build_split(cache: dict, split_path: str, seed: int = 2024, fractions=(0.8, 0.1, 0.1)):
    if os.path.exists(split_path):
        z = np.load(split_path)
        return z["train"], z["val"], z["test"]
    songs = np.unique(cache["song"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(songs))
    n_tr = int(fractions[0] * len(songs))
    n_va = int(fractions[1] * len(songs))
    train_songs = set(songs[order[:n_tr]])
    val_songs = set(songs[order[n_tr : n_tr + n_va]])
    tr = np.array([i for i, s in enumerate(cache["song"]) if s in train_songs])
    va = np.array([i for i, s in enumerate(cache["song"]) if s in val_songs])
    te = np.array([i for i, s in enumerate(cache["song"]) if s not in train_songs and s not in val_songs])
    np.savez(split_path, train=tr, val=va, test=te)
    return tr, va, te


def mae_in_units(pred_z: np.ndarray, y: np.ndarray, y_mean: float, y_std: float) -> float:
    return float(np.abs(pred_z * y_std + y_mean - y).mean())


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict({k: v for k, v in self.shadow.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--split", default="cache/split.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--val-stride", type=int, default=512)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--arch", default="v1", choices=["v1", "v2"])
    ap.add_argument("--windows", type=int, default=1, help="training windows sampled per chart per epoch")
    ap.add_argument("--mirror", action="store_true", help="random left/right mirroring as augmentation")
    ap.add_argument("--n-stat", type=int, default=4)
    ap.add_argument("--wide", type=int, default=128)
    ap.add_argument("--init-from", default="", help="warm-start weights from an existing checkpoint")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} seed={args.seed}", flush=True)

    cache = D.load_cache(args.cache)
    tr, va, te = build_split(cache, args.split)
    print(f"split: train {len(tr)} val {len(va)} test {len(te)} charts", flush=True)

    ds_tr = DS.ChartWindows(
        cache,
        tr,
        window=args.window,
        train=True,
        seed=args.seed,
        repeats=args.windows,
        mirror=args.mirror,
    )
    glob_stats = (ds_tr.glob_mean, ds_tr.glob_std)
    agg_stats = (ds_tr.agg_mean, ds_tr.agg_std)
    y_all = cache["y"].astype(np.float32)
    y_mean, y_std = float(y_all[tr].mean()), float(y_all[tr].std())
    print(f"target mean {y_mean:.3f} std {y_std:.3f}", flush=True)

    loader = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, collate_fn=DS.collate, drop_last=True)

    n_global = int(ds_tr.glob_mean.shape[0])
    n_agg = int(ds_tr.agg_mean.shape[0])
    use_agg = args.arch == "v2"

    def build_net(dropout: float):
        if use_agg:
            return M.ChartTransformerV2(
                d=args.d,
                layers=args.layers,
                heads=args.heads,
                ffn=args.d * 4,
                dropout=dropout,
                n_cont=D.N_CONT,
                n_global=n_global,
                n_agg=n_agg,
                max_len=args.window,
                n_stat=args.n_stat,
                wide=args.wide,
            )
        return M.ChartTransformer(
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ffn=args.d * 4,
            dropout=dropout,
            n_cont=D.N_CONT,
            n_global=n_global,
            max_len=args.window,
        )

    net = build_net(args.dropout).to(device)
    if args.init_from:
        prev = torch.load(args.init_from, map_location="cpu", weights_only=False)
        net.load_state_dict(prev["state_dict"])
        print(f"warm start from {args.init_from} (epoch {prev.get('epoch')})", flush=True)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"params {n_params/1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    steps_per_epoch = len(loader)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = steps_per_epoch * args.warmup

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * p)))

    ema = EMA(net, args.ema)
    ema_net = build_net(0.0).to(device)

    best_mae, best_epoch, bad = 1e9, -1, 0
    history = []
    step = 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        tot, cnt = 0.0, 0
        t0 = time.time()
        for b in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            z = (b["y"] - y_mean) / y_std
            if use_agg:
                pred = net(
                    b["type"], b["cont"], b["line"], b["side"], b["glob"], b["mask"], agg=b["agg"]
                )
            else:
                pred = net(b["type"], b["cont"], b["line"], b["side"], b["glob"], b["mask"])
            loss = torch.nn.functional.smooth_l1_loss(pred, z, beta=0.3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ema.update(net)
            step += 1
            tot += loss.item() * len(z)
            cnt += len(z)
        train_loss = tot / max(cnt, 1)

        pred_raw = INF.predict_charts(
            net,
            cache,
            va,
            glob_stats,
            window=args.window,
            stride=args.val_stride,
            device=device,
            agg_stats=agg_stats,
        )["mean"]
        raw_mae = mae_in_units(pred_raw, y_all[va], y_mean, y_std)

        ema.copy_to(ema_net)
        pred_val = INF.predict_charts(
            ema_net,
            cache,
            va,
            glob_stats,
            window=args.window,
            stride=args.val_stride,
            device=device,
            agg_stats=agg_stats,
        )["mean"]
        ema_mae = mae_in_units(pred_val, y_all[va], y_mean, y_std)
        val_mae = min(raw_mae, ema_mae)
        use_ema = ema_mae <= raw_mae

        dt = time.time() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "ema_mae": ema_mae,
                "raw_mae": raw_mae,
                "lr": lr_at(step),
                "sec": dt,
            }
        )
        msg = f"ep {epoch:03d} loss {train_loss:.4f} raw {raw_mae:.4f} ema {ema_mae:.4f} best {val_mae:.4f}"
        msg += f" lr {lr_at(step):.2e} {dt:.1f}s"
        print(msg, flush=True)

        if val_mae < best_mae - 1e-4:
            best_mae, best_epoch, bad = val_mae, epoch, 0
            state = ema.shadow if use_ema else {k: v.detach().clone() for k, v in net.state_dict().items()}
            torch.save(
                {
                    "state_dict": state,
                    "use_ema": bool(use_ema),
                    "args": {
                        **vars(args),
                        "n_cont": D.N_CONT,
                        "n_global": n_global,
                        "n_agg": n_agg if use_agg else 0,
                    },
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "glob_mean": ds_tr.glob_mean,
                    "glob_std": ds_tr.glob_std,
                    "agg_mean": ds_tr.agg_mean,
                    "agg_std": ds_tr.agg_std,
                    "epoch": epoch,
                    "val_mae": val_mae,
                },
                os.path.join(args.out, "best.pt"),
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch} (best {best_epoch}: {best_mae:.4f})", flush=True)
                break

    meta = {
        "args": vars(args),
        "device": device,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_mae": best_mae,
        "elapsed_sec": time.time() - t_start,
        "y_mean": y_mean,
        "y_std": y_std,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "history": history,
    }
    with open(os.path.join(args.out, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: best val MAE {best_mae:.4f} @ epoch {best_epoch}, {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

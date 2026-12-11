"""Export the stacked model for browser inference.

Writes web/public/model/:
  transformer_<tag>.onnx   one per network, inputs (type, cont[.,.,10], line, side,
                           glob[.,41], mask) -> difficulty in standardised units
  gbdt_<tag>.bin           flat node arrays for the two HistGradientBoosting models
  meta.json                weights, intercept, per-model stats, feature layout

The transformers are exported with explicit attention math so the graph runs on
onnxruntime-web without vendor-specific operators.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(os.path.dirname(HERE), "vendor")
if os.path.isdir(VENDOR):
    sys.path.insert(0, VENDOR)  # onnx / onnxruntime wheels installed with --target vendor
sys.path.insert(0, HERE)

import data as D  # noqa: E402
import model as M  # noqa: E402

N_GLOBAL = D.N_GLOBAL
N_CONT = D.N_CONT


class WebNet(torch.nn.Module):
    """DimSlice wrapper with a fixed (10, 41) input width."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, typ, cont, line, side, glob, mask):
        return self.net(typ, cont, line, side, glob, mask)


def _math_attention(self, x, attn_mask=None):
    b, t, d = x.shape
    y = self.n1(x)
    q = self.q(y).view(b, t, self.h, self.dh).transpose(1, 2)
    k = self.k(y).view(b, t, self.h, self.dh).transpose(1, 2)
    v = self.v(y).view(b, t, self.h, self.dh).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, -1e9)
    a = torch.softmax(scores, dim=-1)
    a = torch.matmul(a, v).transpose(1, 2).reshape(b, t, d)
    x = x + self.o(a)
    y = self.n2(x)
    return x + self.f2(torch.nn.functional.gelu(self.f1(y)))


def export_transformer(net, path, seq=64):
    net.eval()
    dummy = (
        torch.zeros(2, seq, dtype=torch.long),
        torch.zeros(2, seq, N_CONT),
        torch.zeros(2, seq, dtype=torch.long),
        torch.zeros(2, seq, dtype=torch.long),
        torch.zeros(2, N_GLOBAL),
        torch.ones(2, seq, dtype=torch.bool),
    )
    torch.onnx.export(
        net,
        dummy,
        path,
        input_names=["type", "cont", "line", "side", "glob", "mask"],
        output_names=["pred"],
        dynamic_axes={
            "type": {0: "batch", 1: "seq"},
            "cont": {0: "batch", 1: "seq"},
            "line": {0: "batch", 1: "seq"},
            "side": {0: "batch", 1: "seq"},
            "glob": {0: "batch"},
            "mask": {0: "batch", 1: "seq"},
            "pred": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def export_gbdt(model, path):
    trees = []
    for it in model._predictors:
        tp = it[0]
        nodes = tp.nodes
        if np.any(nodes["is_categorical"]):
            raise SystemExit("categorical splits are not supported by the JS evaluator")
        trees.append(nodes)
    m = sum(len(n) for n in trees)
    f = np.zeros(m, np.int32)
    thr = np.zeros(m, np.float32)
    left = np.zeros(m, np.int32)
    right = np.zeros(m, np.int32)
    value = np.zeros(m, np.float32)
    leaf = np.zeros(m, np.uint8)
    miss = np.zeros(m, np.uint8)
    o = 0
    for n in trees:
        k = len(n)
        f[o : o + k] = n["feature_idx"].astype(np.int32)
        thr[o : o + k] = n["num_threshold"].astype(np.float32)
        # child indices are local to the tree; make them absolute for a flat array
        is_leaf = n["is_leaf"].astype(bool)
        left[o : o + k] = np.where(is_leaf, 0, n["left"].astype(np.int32) + o)
        right[o : o + k] = np.where(is_leaf, 0, n["right"].astype(np.int32) + o)
        value[o : o + k] = n["value"].astype(np.float32)
        leaf[o : o + k] = n["is_leaf"].astype(np.uint8)
        miss[o : o + k] = n["missing_go_to_left"].astype(np.uint8)
        o += k
    roots, o = [], 0
    for n in trees:
        roots.append(o)
        o += len(n)
    roots.append(m)
    ints = np.concatenate([f, left, right])  # 3*M int32
    floats = np.concatenate([thr, value])  # 2*M float32
    bytes_ = np.concatenate([leaf, miss])  # 2*M uint8
    with open(path, "wb") as fh:
        fh.write(np.array([len(trees), m], dtype=np.int32).tobytes())
        fh.write(np.array(roots, dtype=np.int32).tobytes())
        fh.write(ints.astype(np.int32).tobytes())
        fh.write(floats.astype(np.float32).tobytes())
        fh.write(bytes_.astype(np.uint8).tobytes())
    # NB: sklearn already folds the learning rate into the stored leaf values.
    return {"trees": len(trees), "nodes": m,
            "baseline": float(np.ravel(model._baseline_prediction)[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="artifacts/model.pt")
    ap.add_argument("--out", default="web/public/model")
    args = ap.parse_args()

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    os.makedirs(args.out, exist_ok=True)

    original = M.Block.forward
    M.Block.forward = _math_attention
    nets_meta, names = [], []
    try:
        for entry in bundle["nets"]:
            tag = entry["tag"]
            gm = np.asarray(entry["glob_mean"], dtype=np.float32)
            gs = np.asarray(entry["glob_std"], dtype=np.float32)
            ng, nc = len(gm), getattr(entry["net"], "n_cont", N_CONT)
            pad_m = np.zeros(N_GLOBAL, dtype=np.float32)
            pad_s = np.ones(N_GLOBAL, dtype=np.float32)
            pad_m[:ng] = gm
            pad_s[:ng] = gs
            fname = "transformer_" + tag + ".onnx"
            export_transformer(WebNet(entry["net"]), os.path.join(args.out, fname))
            nets_meta.append({
                "tag": tag, "file": fname, "bytes": os.path.getsize(os.path.join(args.out, fname)),
                "n_cont": int(nc), "n_global": int(ng),
                "y_mean": float(entry["y_mean"]), "y_std": float(entry["y_std"]),
                "glob_mean": pad_m.tolist(), "glob_std": pad_s.tolist(),
            })
            names += [tag + ":mean", tag + ":max"]
            print("exported", fname)
    finally:
        M.Block.forward = original

    gbdts_meta = []
    for hgb in bundle["hgbs"]:
        tag = hgb["tag"]
        fname = "gbdt_" + tag + ".bin"
        info = export_gbdt(hgb["model"], os.path.join(args.out, fname))
        gbdts_meta.append({"tag": tag, "file": fname, "bytes": os.path.getsize(os.path.join(args.out, fname)),
                           "kind": hgb["kind"], **info})
        names.append(tag)
        print("exported", fname, info)

    total_bytes = sum(m["bytes"] for m in nets_meta + gbdts_meta)
    meta = {
        "total_bytes": total_bytes,
        "window": int(bundle.get("window", 512)),
        "stride": int(bundle.get("stride", 256)),
        "weights": [float(w) for w in bundle["weights"]],
        "intercept": float(bundle["intercept"]),
        "feature_names": names,
        "nets": nets_meta,
        "gbdts": gbdts_meta,
        "metrics": bundle["metrics"],
        "n_cont": N_CONT,
        "n_global": N_GLOBAL,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("wrote", os.path.join(args.out, "meta.json"), "features:", names)


if __name__ == "__main__":
    main()

"""Compare the browser artifacts (ONNX + GBDT binaries) with the PyTorch predictor."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENDOR = os.path.join(ROOT, "vendor")
if os.path.isdir(VENDOR):
    sys.path.insert(0, VENDOR)
sys.path.insert(0, HERE)

import data as D  # noqa: E402

OUT = os.path.join(ROOT, "web", "public", "model")


def load_meta():
    with open(os.path.join(OUT, "meta.json")) as f:
        return json.load(f)


def starts_for(n, meta, w, s):
    if n <= w:
        return [0]
    st = list(range(0, n - w + 1, s))
    if st[-1] != n - w:
        st.append(n - w)
    return st


def run_net(sess, entry, notes, cont, glob, meta):
    w, s = meta["window"], meta["stride"]
    gm = np.asarray(entry["glob_mean"], dtype=np.float32)
    gs = np.asarray(entry["glob_std"], dtype=np.float32)
    gz = ((glob - gm) / gs).astype(np.float32)
    starts = starts_for(len(notes), meta, w, s)
    T = min(w, len(notes))
    feeds = {
        "type": np.zeros((len(starts), T), np.int64),
        "cont": np.zeros((len(starts), T, 10), np.float32),
        "line": np.zeros((len(starts), T), np.int64),
        "side": np.zeros((len(starts), T), np.int64),
        "glob": np.repeat(gz[None], len(starts), axis=0),
        "mask": np.zeros((len(starts), T), bool),
    }
    for i, st in enumerate(starts):
        n = min(w, len(notes) - st)
        feeds["type"][i, :n] = notes[st : st + n, 1].astype(np.int64)
        feeds["cont"][i, :n] = cont[st : st + n, :10]
        feeds["line"][i, :n] = np.clip(notes[st : st + n, 6], 0, 31).astype(np.int64)
        feeds["side"][i, :n] = np.clip(notes[st : st + n, 7], 0, 1).astype(np.int64)
        feeds["mask"][i, :n] = True
    pred = sess.run(["pred"], feeds)[0] * entry["y_std"] + entry["y_mean"]
    return float(pred.mean()), float(pred.max())


def gbdt_predict(path, info, x):
    blob = open(path, "rb").read()
    trees, m = np.frombuffer(blob[:8], np.int32)
    o = 8
    roots = np.frombuffer(blob[o : o + 4 * (trees + 1)], np.int32)
    o += 4 * (trees + 1)
    ints = np.frombuffer(blob[o : o + 12 * m], np.int32).reshape(3, m)
    o += 12 * m
    floats = np.frombuffer(blob[o : o + 8 * m], np.float32).reshape(2, m)
    o += 8 * m
    leafs = np.frombuffer(blob[o : o + 2 * m], np.uint8).reshape(2, m)
    f, left, right = ints
    thr, value = floats
    is_leaf, miss = leafs
    total = info["baseline"]
    for t in range(trees):
        node = int(roots[t])
        while not is_leaf[node]:
            v = x[f[node]]
            if np.isnan(v):
                node = left[node] if miss[node] else right[node]
            elif v <= thr[node]:
                node = left[node]
            else:
                node = right[node]
        total += float(value[node])  # leaf values already include the learning rate
    return float(total)


def main():
    import onnxruntime as ort

    meta = load_meta()
    sess = {
        e["tag"]: ort.InferenceSession(os.path.join(OUT, e["file"]), providers=["CPUExecutionProvider"])
        for e in meta["nets"]
    }
    gbdt = {g["tag"]: g for g in meta["gbdts"]}

    from predictor import Predictor

    torch_pred = Predictor(os.path.join(ROOT, "artifacts", "model.pt"))
    cache = D.load_cache(os.path.join(ROOT, "cache", "charts.npz"))
    names = list(cache["name"])
    pick = [names[i] for i in range(0, len(names), max(1, len(names) // 10))][:10]
    worst = 0.0
    for nm in pick:
        i = names.index(nm)
        notes = cache["notes"][cache["offsets"][i] : cache["offsets"][i + 1]]
        m = cache["meta"][i]
        cont = D.chart_cont(notes, float(m[3]))
        tier = int(cache["diff"][i])
        glob = D.chart_global(notes, m, tier)
        agg = D.chart_aggregate(notes, m, tier)
        feats = []
        for e in meta["nets"]:
            mean, mx = run_net(sess[e["tag"]], e, notes, cont, glob, meta)
            feats += [mean, mx]
        for g in meta["gbdts"]:
            x = glob if g["kind"] == "glob41" else agg
            feats.append(gbdt_predict(os.path.join(OUT, g["file"]), g, x.astype(np.float32)))
        pred = float(np.dot(feats, np.asarray(meta["weights"])) + meta["intercept"])
        with open(os.path.join(ROOT, "data", "Phigros_Resource-chart", nm + ".json"), encoding="utf-8") as f:
            chart = json.load(f)
        ref = torch_pred.predict(chart, tier=tier)["difficulty"]
        worst = max(worst, abs(pred - ref))
        print(f"{nm:45s} web {pred:6.2f}  torch {ref:6.2f}  d {pred - ref:+.3f}")
    print(f"max abs diff {worst:.3f}")


if __name__ == "__main__":
    main()

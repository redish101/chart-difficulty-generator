
"""Per-note judge-line state features (experiment v7).

The 81-dim aggregates know how much the lines move, but not *when*: every note is
judged against the line's position, speed, rotation and visibility at that
instant. Line coordinates are normalised to [0, 1] with 0.5 at the centre and
note x runs over +-9, so a note's on-screen x is note_x + (line_x - 0.5) * 18.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

MIN_DUR = 16.0  # ms; shorter events are instant snaps, not sweeps


def _events(line, key, extra, speed_value=False):
    ev = []
    for e in line.get(key, []):
        if speed_value:
            v = float(e.get("value", 1.0))
            vals = [v, v]
        else:
            vals = [float(e.get(c, 0.0)) for c in extra]
        ev.append([float(e.get("startTime", 0.0)), float(e.get("endTime", 0.0))] + vals)
    if not ev:
        return np.zeros((0, 2 + 2), dtype=np.float64) if speed_value else np.zeros((0, 2 + len(extra)), dtype=np.float64)
    a = np.asarray(ev, dtype=np.float64)
    return a[np.argsort(a[:, 0], kind="stable")]


def _index(ev, t):
    return np.clip(np.searchsorted(ev[:, 0], t, side="right") - 1, 0, len(ev) - 1)


def _lerp(ev, idx, t, c0, c1):
    s, e = ev[idx, 0], ev[idx, 1]
    span = np.maximum(e - s, 1e-6)
    f = np.clip((t - s) / span, 0.0, 1.0)
    return ev[idx, c0] + (ev[idx, c1] - ev[idx, c0]) * f


def _velocity(ev, idx, c0, c1, scale):
    dur = np.maximum(ev[idx, 1] - ev[idx, 0], MIN_DUR) / 1000.0
    return (ev[idx, c1] - ev[idx, c0]) / dur * scale


def chart_line_state(chart: dict):
    """Return (times_ms, per-note [L, 7], aggregate [F])."""
    lines = chart["judgeLineList"]
    rows = []
    for li, line in enumerate(lines):
        for side, key in enumerate(("notesAbove", "notesBelow")):
            for n in line.get(key, ()):
                rows.append((float(n["time"]), li, float(n.get("positionX", 0.0)),
                             float(n.get("type", 0)), float(n.get("holdTime", 0.0))))
    rows.sort(key=lambda r: r[0])
    if not rows:
        return np.zeros(0), np.zeros((0, 7)), np.zeros(0)
    t = np.asarray([r[0] for r in rows])

    per_line = {}
    for r in rows:
        per_line.setdefault(r[1], []).append(r[0])

    tracks = {}
    for li, ts in per_line.items():
        line = lines[li]
        tt = np.asarray(ts)
        move = _events(line, "judgeLineMoveEvents", ("start", "end", "start2", "end2"))
        rot = _events(line, "judgeLineRotateEvents", ("start", "end"))
        spd = _events(line, "speedEvents", (), speed_value=True)
        dis = _events(line, "judgeLineDisappearEvents", ("start", "end"))
        m = len(tt)
        if len(move):
            i = _index(move, tt)
            lx = (move[i, 2] + (move[i, 3] - move[i, 2]) * np.clip((tt - move[i, 0]) / np.maximum(move[i, 1] - move[i, 0], 1e-6), 0, 1) - 0.5) * 2.0
            vy = _lerp(move, i, tt, 4, 5)
            vx = _velocity(move, i, 2, 3, 2.0)
        else:
            lx = np.zeros(m); vy = np.zeros(m); vx = np.zeros(m)
        if len(rot):
            i = _index(rot, tt)
            ang = _lerp(rot, i, tt, 2, 3)
            w = _velocity(rot, i, 2, 3, 1.0)
            snapdur = rot[i, 1] - rot[i, 0]
            snapdeg = np.abs(rot[i, 3] - rot[i, 2])
        else:
            ang = np.zeros(m); w = np.zeros(m); snapdur = np.ones(m) * 999; snapdeg = np.zeros(m)
        sp = _lerp(spd, _index(spd, tt), tt, 2, 3) if len(spd) else np.ones(m)
        dv = _lerp(dis, _index(dis, tt), tt, 2, 3) if len(dis) else np.ones(m)
        tracks[li] = (lx, vx, ang, np.abs(w), sp, dv, (snapdur < MIN_DUR) & (snapdeg > 5.0))

    feats = np.zeros((len(rows), 7))
    pos = {}
    for i, r in enumerate(rows):
        j = pos.get(r[1], 0)
        feats[i, :6] = [c[j] for c in tracks[r[1]][:6]]
        feats[i, 6] = tracks[r[1]][6][j]
        pos[r[1]] = j + 1

    x_note = np.asarray([r[2] for r in rows]) / 9.0
    hold = np.asarray([r[4] for r in rows]) / 1000.0
    line_idx = np.asarray([r[1] for r in rows], dtype=float)
    lx, vx, ang, w, spd, vis, snap = (feats[:, i] for i in range(7))
    rel = x_note - lx                       # note offset from its line's centre
    abx = x_note + lx                       # absolute note x, both normalised to +-1
    dt = np.diff(t, prepend=t[:1]) / 1000.0
    dt[0] = 0.0
    dur = max(float(t[-1]) / 1000.0, 1e-3)
    switch = (np.diff(line_idx) != 0) & (dt[1:] < 0.4)
    invisible = vis < 0.5
    agg = np.array(
        [
            vx.mean(), np.percentile(np.abs(vx), 95), np.abs(vx).max(),
            (np.abs(vx) > 0.5).mean(), (np.abs(vx) > 1.5).mean(),
            np.abs(lx).mean(), np.percentile(np.abs(lx), 95),
            np.abs(rel).mean(), np.percentile(np.abs(rel), 95), np.abs(rel).max(),
            np.abs(abx).mean(), np.abs(abx).std(),
            w.mean(), np.percentile(w, 95), w.max(),
            np.abs(ang).mean(), np.percentile(np.abs(ang), 95),
            snap.mean(),
            invisible.mean(), vis.mean(), np.abs(rel[invisible]).mean() if invisible.any() else 0.0,
            spd.mean(), spd.std(), np.percentile(spd, 95), spd.max(),
            (spd > 2.0).mean(), (spd < 0.9).mean(),
            switch.sum() / dur,
            np.abs(np.diff(abx)).mean() if len(abx) > 1 else 0.0,
            np.percentile(dt, 95),
            np.abs(vx).mean() * np.abs(rel).mean(),
            np.corrcoef(lx, x_note)[0, 1] if lx.std() > 1e-6 and x_note.std() > 1e-6 else 0.0,
            np.abs(rel[hold > 0.3]).mean() if (hold > 0.3).any() else 0.0,
            (hold > 0.3).mean() * (invisible.mean()),
        ]
    )
    return t, feats, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/charts.npz")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/exp/line_feats.npz")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cache = D.load_cache(args.cache)
    names = cache["name"]
    n = len(names) if args.limit <= 0 else args.limit
    aggs = []
    for i in range(n):
        with open(os.path.join(args.data, "Phigros_Resource-chart", str(names[i]) + ".json"), encoding="utf-8") as f:
            chart = json.load(f)
        aggs.append(chart_line_state(chart)[2])
        if (i + 1) % 200 == 0:
            print(i + 1, flush=True)
    A = np.stack(aggs).astype(np.float32)
    np.savez_compressed(args.out, X=A, names=names[:n])
    print("wrote", args.out, A.shape, flush=True)


if __name__ == "__main__":
    main()

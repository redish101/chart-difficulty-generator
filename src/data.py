"""Chart parsing, label pairing and feature building for Phigros difficulty regression.

The raw resource dump stores one JSON per (song, difficulty). Label pairing with
difficulty.tsv requires Unicode NFKD normalisation: several song names in the TSV
use decomposed kana while folder names use composed forms, so a naive equality
match silently drops ~19 songs.
"""

from __future__ import annotations

import json
import math
import os
import unicodedata

import numpy as np

DIFFS = ("EZ", "HD", "IN", "AT")
N_NOTE_TYPES = 8
N_LINES = 32
NOTE_COLS = ("time", "type", "x", "hold", "speed", "floor", "line", "side")
N_CONT = 10  # 6 base + local density features
EVENT_KEYS = ("judgeLineMoveEvents", "judgeLineRotateEvents", "speedEvents", "judgeLineDisappearEvents")
N_META = 4 + len(EVENT_KEYS) + 5  # + counts, motion energies, rotation duration
META_MOVE_ENERGY = 8
META_ROT_ENERGY = 9
META_ROT_MAX = 10
META_ROT_DUR = 11
META_MOVE_DUR = 12


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower().replace(" ", "").replace("_", "").replace("-", "")


def load_labels(info_dir: str) -> dict[str, dict[str, float]]:
    path = os.path.join(info_dir, "difficulty.tsv")
    out: dict[str, dict[str, float]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()
            if not line.strip():
                continue
            parts = line.split("\t")
            key = norm_key(parts[0])
            vals = {}
            for name, v in zip(DIFFS, parts[1:]):
                v = v.strip()
                if v:
                    vals[name] = float(v)
            out[key] = vals
    return out


def parse_chart(path: str):
    """Return (notes[L,8] float32, meta[N_META] float32) for one chart file."""
    with open(path, encoding="utf-8") as f:
        chart = json.load(f)
    return parse_chart_obj(chart)


# --- RPE / Phira chart support -------------------------------------------------
# Charts from Phira (and Re:PhiEdit) share the key name "judgeLineList" but use a
# different schema: notes live in `line["notes"]`, times are `[beat, num, den]`
# 1/4-beat tuples against a global `BPMList`, positions are pixels (-540..540)
# instead of Phigros' -9..9 units, and judge-line events are grouped per layer
# (moveXEvents / moveYEvents / rotateEvents / speedEvents / alphaEvents).
# convert_rpe() rewrites such a chart into the official layout so the rest of the
# pipeline (training features, ONNX exports, the browser) needs no special case.

RPE_PX_PER_UNIT = 60.0  # 540 px <-> 9 Phigros units


def _is_rpe(chart: dict) -> bool:
    if "BPMList" in chart:
        return True
    for line in chart.get("judgeLineList", ()):
        if "notes" in line or "eventLayers" in line:
            return True
    return False


def _beats(spec) -> float:
    """RPE time -> beats.  Either a plain number or [beat, num, den]."""
    if isinstance(spec, (int, float)):
        return float(spec)
    if isinstance(spec, (list, tuple)) and spec:
        first = float(spec[0])
        if len(spec) >= 3 and float(spec[2]) != 0.0:
            return first + float(spec[1]) / float(spec[2])
        return first
    return 0.0


def _beat_to_ms(bpm_list) -> tuple:
    """Piecewise beat -> millisecond converter, plus the chart's opening BPM."""
    segs = sorted(
        ((_beats(e.get("startTime", [0, 0, 1])), float(e.get("bpm", 120.0))) for e in bpm_list),
        key=lambda s: s[0],
    )
    if not segs:
        segs = [(0.0, 120.0)]

    def conv(beat: float) -> float:
        total = 0.0
        for i, (start, bpm) in enumerate(segs):
            stop = segs[i + 1][0] if i + 1 < len(segs) else float("inf")
            if beat <= start:
                break
            total += (min(beat, stop) - start) * 60000.0 / bpm
            if beat <= stop:
                break
        return total

    return conv, segs[0][1]


def convert_rpe(chart: dict) -> dict:
    """Rewrite an RPE / Phira chart into the official Phigros JSON layout."""
    beat_ms, base_bpm = _beat_to_ms(chart.get("BPMList") or [])
    ms_per_unit = 60000.0 / (base_bpm * 32.0)
    # Official note times are 1/32 beat; express RPE beats in that same unit so
    # parse_chart_obj's bpm * 32 conversion lands on the real milliseconds.
    def units(spec) -> float:
        return beat_ms(_beats(spec)) / ms_per_unit

    out_lines = []
    for line in chart.get("judgeLineList", ()):
        move, rot, spd, disap = [], [], [], []
        for layer in line.get("eventLayers") or [line]:
            for e in layer.get("moveXEvents", ()):
                move.append(
                    {
                        "startTime": beat_ms(_beats(e.get("startTime"))),
                        "endTime": beat_ms(_beats(e.get("endTime"))),
                        "start": float(e.get("start", 0.0)) / RPE_PX_PER_UNIT,
                        "end": float(e.get("end", 0.0)) / RPE_PX_PER_UNIT,
                        "start2": 0.0,
                        "end2": 0.0,
                    }
                )
            for e in layer.get("moveYEvents", ()):
                move.append(
                    {
                        "startTime": beat_ms(_beats(e.get("startTime"))),
                        "endTime": beat_ms(_beats(e.get("endTime"))),
                        "start": 0.0,
                        "end": 0.0,
                        "start2": float(e.get("start", 0.0)) / RPE_PX_PER_UNIT,
                        "end2": float(e.get("end", 0.0)) / RPE_PX_PER_UNIT,
                    }
                )
            for e in layer.get("rotateEvents", ()):
                rot.append(
                    {
                        "startTime": beat_ms(_beats(e.get("startTime"))),
                        "endTime": beat_ms(_beats(e.get("endTime"))),
                        "start": float(e.get("start", 0.0)),
                        "end": float(e.get("end", 0.0)),
                    }
                )
            for e in layer.get("speedEvents", ()):
                spd.append(
                    {
                        "startTime": beat_ms(_beats(e.get("startTime"))),
                        "endTime": beat_ms(_beats(e.get("endTime"))),
                        "start": float(e.get("start", 0.0)),
                        "end": float(e.get("end", 0.0)),
                    }
                )
            for e in layer.get("alphaEvents", ()):
                if float(e.get("end", 255.0)) <= 0.5:
                    disap.append(
                        {
                            "startTime": beat_ms(_beats(e.get("startTime"))),
                            "endTime": beat_ms(_beats(e.get("endTime"))),
                            "start": 0.0,
                            "end": 0.0,
                        }
                    )

        above, below = [], []
        for n in line.get("notes", ()):
            if isinstance(n.get("isFake"), (int, float)) and n["isFake"]:
                continue
            start = units(n.get("startTime"))
            hold = units(n.get("endTime")) - start if int(n.get("type", 0)) == 3 else 0.0
            note = {
                "time": start,
                "type": int(n.get("type", 0)),
                "positionX": float(n.get("positionX", 0.0)) / RPE_PX_PER_UNIT,
                "holdTime": max(hold, 0.0),
                "speed": float(n.get("speed", 1.0)),
                "floorPosition": 0.0,
            }
            (above if int(n.get("above", 1)) == 1 else below).append(note)

        out_lines.append(
            {
                "bpm": base_bpm,
                "notesAbove": above,
                "notesBelow": below,
                "judgeLineMoveEvents": move,
                "judgeLineRotateEvents": rot,
                "speedEvents": spd,
                "judgeLineDisappearEvents": disap,
            }
        )
    return {"judgeLineList": out_lines}


def parse_chart_obj(chart: dict):
    """Return (notes[L,8], meta[N_META]) for an already-decoded chart JSON object.

    meta = bpm, n_lines, n_events, duration_s, per-event-type counts,
    move energy, rotation energy, max rotation, rotation duration, move duration.
    """
    if _is_rpe(chart):
        chart = convert_rpe(chart)
    lines = chart["judgeLineList"]
    # Note times are not milliseconds: the official format stores them in 1/32 of
    # a beat, so one unit is 60/(bpm*32) seconds (a 140 BPM chart: 13.4 ms).
    # Event start/endTime *are* milliseconds. Mixing the two made every chart look
    # ~13x shorter than it is (996 notes "in 10.7 s").
    bpm = max(float(l.get("bpm", 120.0)) for l in lines) if lines else 120.0
    ms_per_unit = 60000.0 / (bpm * 32.0)
    rows = []
    n_events = 0
    ev_counts = [0] * len(EVENT_KEYS)
    # Judge-line motion: how far lines travel and how much they rotate, and over
    # how much wall-clock time. Gimmick-heavy charts read harder than their note
    # density suggests, which is exactly where EZ/HD predictions are worst.
    move_energy = rot_energy = rot_max = 0.0
    move_dur = rot_dur = 0.0
    for li, line in enumerate(lines):
        for ei, k in enumerate(EVENT_KEYS):
            ev_counts[ei] += len(line.get(k, []))
        n_events += sum(len(line.get(k, [])) for k in EVENT_KEYS)
        for e in line.get("judgeLineMoveEvents", []):
            d1 = float(e.get("end", 0.0)) - float(e.get("start", 0.0))
            d2 = float(e.get("end2", 0.0)) - float(e.get("start2", 0.0))
            move_energy += math.hypot(d1, d2)
            move_dur += max(0.0, float(e.get("endTime", 0.0)) - float(e.get("startTime", 0.0)))
        for e in line.get("judgeLineRotateEvents", []):
            d = abs(float(e.get("end", 0.0)) - float(e.get("start", 0.0)))
            rot_energy += d
            rot_max = max(rot_max, d)
            rot_dur += max(0.0, float(e.get("endTime", 0.0)) - float(e.get("startTime", 0.0)))
        for side, key in enumerate(("notesAbove", "notesBelow")):
            for n in line.get(key, []):
                rows.append(
                    (
                        float(n["time"]) * ms_per_unit,
                        float(n["type"]),
                        float(n.get("positionX", 0.0)),
                        float(n.get("holdTime", 0.0)) * ms_per_unit,
                        float(n.get("speed", 1.0)),
                        float(n.get("floorPosition", 0.0)),
                        float(li),
                        float(side),
                    )
                )
    rows.sort(key=lambda r: r[0])
    notes = np.asarray(rows, dtype=np.float32)
    if notes.size == 0:
        notes = np.zeros((0, 8), dtype=np.float32)
    duration = float((notes[:, 0] + notes[:, 3]).max()) / 1000.0 if len(notes) else 0.0
    meta = np.array(
        [bpm, len(lines), n_events, duration]
        + ev_counts
        + [move_energy, rot_energy, rot_max, rot_dur / 1000.0, move_dur / 1000.0],
        dtype=np.float32,
    )
    return notes, meta


def build_cache(data_dir: str, cache_path: str) -> dict:
    chart_dir = os.path.join(data_dir, "Phigros_Resource-chart")
    labels = load_labels(os.path.join(data_dir, "Phigros_Resource-info"))
    folders = sorted(f for f in os.listdir(chart_dir) if os.path.isdir(os.path.join(chart_dir, f)))

    all_notes, all_meta, offsets = [], [], [0]
    ys, diffs, songs, names = [], [], [], []
    skipped = 0
    for folder in folders:
        key = norm_key(folder.rsplit(".", 1)[0])
        if key not in labels:
            skipped += 1
            continue
        for name in DIFFS:
            if name not in labels[key]:
                continue
            path = os.path.join(chart_dir, folder, name + ".json")
            if not os.path.exists(path):
                continue
            notes, meta = parse_chart(path)
            if len(notes) < 8:
                continue
            all_notes.append(notes)
            all_meta.append(meta)
            offsets.append(offsets[-1] + len(notes))
            ys.append(labels[key][name])
            diffs.append(DIFFS.index(name))
            songs.append(key)
            names.append(folder + "/" + name)

    cache = {
        "notes": np.concatenate(all_notes).astype(np.float32),
        "meta": np.asarray(all_meta, dtype=np.float32),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "y": np.asarray(ys, dtype=np.float32),
        "diff": np.asarray(diffs, dtype=np.int8),
        "song": np.asarray(songs),
        "name": np.asarray(names),
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **cache)
    print(f"cached {len(ys)} charts from {len(set(songs))} songs ({skipped} folders skipped) -> {cache_path}")
    return cache


def load_cache(cache_path: str) -> dict:
    z = np.load(cache_path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def chart_cont(notes: np.ndarray, duration: float) -> np.ndarray:
    """Per-note continuous features, shape [L, N_CONT]."""
    t_ms = notes[:, 0]
    dt = np.diff(t_ms, prepend=t_ms[:1]) / 1000.0
    dt[0] = 0.0
    dt_n = np.log1p(np.clip(dt, 0.0, 5.0) * 20.0)
    x_n = np.clip(notes[:, 2], -9.0, 9.0) / 4.5
    hold_n = np.log1p(np.clip(notes[:, 3], 0.0, 4000.0) / 100.0)
    speed_n = np.log1p(np.clip(notes[:, 4], 0.0, 10.0))
    floor = notes[:, 5]
    floor_n = np.sign(floor) * np.log1p(np.abs(floor)) / 5.0
    rel_t = np.clip(t_ms / 1000.0 / max(duration, 1e-3), 0.0, 1.0)

    # Local density: how many notes sit within +/-0.5 s, +/-1 s, and in the same
    # chord (+/-30 ms). Cheap to compute from the sorted times, and it gives the
    # model the "notes per second around me" signal it cannot easily infer from
    # raw time deltas alone.
    t_sorted = t_ms
    def _count(win_ms: float) -> np.ndarray:
        hi = np.searchsorted(t_sorted, t_sorted + win_ms, side="right")
        lo = np.searchsorted(t_sorted, t_sorted - win_ms, side="left")
        return (hi - lo).astype(np.float32)

    cnt05 = np.log1p(_count(500.0)) / 4.0
    cnt1 = np.log1p(_count(1000.0)) / 4.5
    chord = np.log1p(_count(30.0)) / 2.0
    dt_next = np.diff(t_ms, append=t_ms[-1:]) / 1000.0
    dt_next_n = np.log1p(np.clip(dt_next, 0.0, 5.0) * 20.0)
    return np.stack(
        [dt_n, x_n, hold_n, speed_n, floor_n, rel_t, cnt05, cnt1, chord, dt_next_n], axis=1
    ).astype(np.float32)


TIERS = ("EZ", "HD", "IN", "AT")


def tier_index(tier) -> int:
    """Map a tier name ("IN") or index (2) to 0..3, or -1 when unknown."""
    if isinstance(tier, str):
        name = tier.upper()
        return TIERS.index(name) if name in TIERS else -1
    try:
        k = int(tier)
    except (TypeError, ValueError):
        return -1
    return k if 0 <= k < 4 else -1


def tier_onehot(tier) -> np.ndarray:
    """One-hot over (EZ, HD, IN, AT, unknown).

    The chart file itself is named after its difficulty tier, so the tier is
    available at prediction time; it turns a 0.5-18.0 regression into four much
    narrower ones (EZ tops out near 10, AT starts near 13).
    """
    v = np.zeros(5, dtype=np.float32)
    v[tier_index(tier) if tier_index(tier) >= 0 else 4] = 1.0
    return v


def chart_global(notes: np.ndarray, meta: np.ndarray, tier=None) -> np.ndarray:
    """Chart-level summary vector (N_GLOBAL,), raw (not standardised).

    Deliberately includes the strong hand-crafted statistics (multi-scale peak
    note density, x spread, chord size, hold length, scroll speed, judge-line
    event rates per type): the note stream adds pattern detail, but density and
    gimmick intensity carry most of the difficulty signal.
    """
    bpm, n_lines, n_events, duration = (float(meta[i]) for i in range(4))
    n = len(notes)
    duration = max(duration, 1e-3)
    if n == 0:
        return np.concatenate([np.zeros(N_GLOBAL - 5, dtype=np.float32), tier_onehot(tier)])
    types, x, hold, t = notes[:, 1], notes[:, 2], notes[:, 3] / 1000.0, notes[:, 0] / 1000.0

    def ratio(code: int) -> float:
        return float((types == code).mean())

    def window_density(w: float) -> np.ndarray:
        idx = np.searchsorted(t, t + w, side="right")
        return (idx - np.arange(n)).astype(np.float64) / w

    d05, d1, d2 = window_density(0.5), window_density(1.0), window_density(2.0)
    holds = hold[hold > 0]
    _, chord_cnt = np.unique(np.round(t, 3), return_counts=True)
    ev = [float(meta[4 + i]) / duration for i in range(len(EVENT_KEYS))]

    # Judge-line motion (normalised by chart length / event duration).
    rot_e = float(meta[META_ROT_ENERGY])
    rot_d = float(meta[META_ROT_DUR])
    mov_e = float(meta[META_MOVE_ENERGY])
    mov_d = float(meta[META_MOVE_DUR])
    motion = [
        rot_e / duration,
        rot_e / max(rot_d, 0.1),
        float(meta[META_ROT_MAX]),
        np.log1p(mov_e) / 6.0,
        mov_e / max(mov_d, 0.1),
        min(rot_d / duration, 5.0),
        min(mov_d / duration, 5.0),
    ]

    # Key patterns: chords, jumps, jacks, direction reversals, hand switches.
    dx = np.diff(x)
    dt_s = np.diff(t)
    close = (dt_s > 0) & (dt_s < 0.25)
    if close.sum() >= 4:
        step = np.abs(dx[close])
        ddx = dx[close]
        rev = float((np.sign(ddx[:-1]) * np.sign(ddx[1:]) < 0).mean()) if len(ddx) > 1 else 0.0
        hand = float((np.sign(x[:-1]) != np.sign(x[1:]))[close].mean())
        jack = float((np.abs(dx) < 0.6)[close].mean())
        jump = float((np.abs(dx) > 2.0)[close].mean())
        step_mean = float(step.mean())
    else:
        rev = hand = jack = jump = step_mean = 0.0
    uniq_t, inv = np.unique(np.round(t, 3), return_inverse=True)
    spread = np.zeros(len(uniq_t))
    np.maximum.at(spread, inv, x)
    np.minimum.at(spread, inv, -x)
    chord_spread = spread  # max-min per chord
    chord_spread = np.where(chord_cnt > 1, chord_spread, 0.0)
    keys = [
        float(chord_spread.mean()),
        float(chord_spread.max()),
        jack,
        jump,
        step_mean,
        rev,
        hand,
    ]

    base = np.array(
        [
            np.log1p(n),
            duration,
            n / duration,
            bpm,
            n_lines,
            n_events / duration,
            ratio(3),
            ratio(4),
            ratio(1),
            ratio(2),
            float(d05.max()),
            float(d1.max()),
            float(d2.max()),
            float(np.percentile(d1, 95)),
            float(d1.mean()),
            float(x.std()),
            float(len(np.unique(np.round(x, 2))) / max(n, 1)),
            float(chord_cnt.mean()),
            float(chord_cnt.max()),
            float(holds.mean()) if len(holds) else 0.0,
            float(holds.max()) if len(holds) else 0.0,
            float(notes[:, 4].mean()),
            float(notes[:, 4].max()),
            *ev,
            *motion,
            *keys,
        ],
        dtype=np.float32,
    )
    return np.concatenate([base, tier_onehot(tier)])


N_GLOBAL = 27 + 7 + 7 + 5  # base + judge-line motion + key patterns + tier one-hot


def chart_aggregate(notes: np.ndarray, meta: np.ndarray, tier=None) -> np.ndarray:
    """N_GLOBAL global features + mean/std/p95/max of every per-note feature (85 dims).

    This is the best single model's input (HGB, test MAE 0.880): distributions of the
    per-note features carry information that their global averages lose.
    """
    cont = chart_cont(notes, float(meta[3]))
    agg = np.concatenate([cont.mean(0), cont.std(0), np.percentile(cont, 95, axis=0), cont.max(0)])
    return np.concatenate([chart_global(notes, meta, tier), agg]).astype(np.float32)


def window_starts(length: int, window: int, stride: int, random_shift: bool, rng=None):
    if length <= window:
        return [0]
    if not random_shift:
        starts = list(range(0, length - window + 1, stride))
        if starts[-1] != length - window:
            starts.append(length - window)
        return starts
    return [int(rng.integers(0, length - window + 1))]

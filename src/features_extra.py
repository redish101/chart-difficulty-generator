"""Extra aggregate features: temporal profile, stamina (long density windows), key patterns."""
import numpy as np

NAME = "extra-v1"
FEATURES = [
    "seg_nps_cv", "seg_nps_log_max_ratio", "seg_nps_trend", "seg_late_early",
    "notes_per_beat", "notes_per_beat_p95", "npb_max", "sustain_frac",
    "burst_len_max", "burst_len_mean", "dt_in_burst_ratio",
    "chord3_frac", "chord4_frac", "hold_conc_max", "hold_conc_mean",
    "x_travel_per_s", "d4_mean_over_d1_max", "d8_mean_over_d1_max",
]


def chart_extra(notes, meta):
    out = np.zeros(len(FEATURES), dtype=np.float32)
    n = len(notes)
    bpm = max(float(meta[0]), 1.0)
    dur = max(float(meta[3]), 1e-3)
    if n < 8:
        return out
    t = notes[:, 0] / 1000.0
    x = notes[:, 2]
    hold = notes[:, 3] / 1000.0

    # --- temporal profile: 10 equal segments ---
    edges = np.linspace(0.0, dur, 11)
    cnt = np.histogram(t, bins=edges)[0].astype(np.float64)
    segnps = cnt / np.diff(edges)
    segnps = segnps + 0.01
    mean_nps = segnps.mean()
    cv = segnps.std() / mean_nps
    log_ratio = np.log(np.percentile(segnps, 90) / np.percentile(segnps, 20) + 1e-6)
    trend = np.polyfit(np.arange(10), segnps / mean_nps, 1)[0]
    late_early = np.log((segnps[5:].mean() + 0.1) / (segnps[:5].mean() + 0.1))

    # --- density at multiple windows, sampled at note times ---
    def win_density(w):
        idx = np.searchsorted(t, t + w, side="right")
        return (idx - np.arange(n)).astype(np.float64) / w

    d1 = win_density(1.0)
    d4 = win_density(4.0)
    d8 = win_density(8.0)
    beats = bpm / 60.0
    npb = d1 / beats
    sustain = float((d1 >= 0.7 * d1.max()).mean()) if d1.max() > 0 else 0.0

    # --- burst structure: consecutive notes closer than 80 ms ---
    dt = np.diff(t)
    fast = dt < 0.08
    if fast.any():
        runs, cur = [], 0
        for f in fast:
            if f:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        runs = np.array(runs, dtype=np.float64)
        burst_max = float(runs.max())
        burst_mean = float(runs.mean())
        burst_ratio = float(dt[fast].mean() / max(dt.mean(), 1e-6))
    else:
        burst_max = burst_mean = burst_ratio = 0.0

    # --- chords (notes within 40 ms) and holds ---
    tb = np.round(t / 0.04).astype(np.int64)
    uniq, cnts = np.unique(tb, return_counts=True)
    chord3 = float((cnts >= 3).mean())
    chord4 = float((cnts >= 4).mean())

    if hold.size and (hold > 0).any():
        st = t[hold > 0]
        en = st + hold[hold > 0]
        order = np.argsort(np.concatenate([st, en]))
        pts = np.concatenate([st, en])[order]
        delta = np.concatenate([np.ones(len(st)), -np.ones(len(st))])[order]
        conc = np.cumsum(delta)
        conc_max = float(conc.max())
        conc_mean = float(conc.mean())
    else:
        conc_max = conc_mean = 0.0

    travel = float(np.abs(np.diff(x)).sum() / dur) if n > 1 else 0.0
    d1max = max(float(d1.max()), 1e-6)

    out[:] = np.array([
        cv, log_ratio, trend, late_early,
        float(n / (dur * beats)), float(np.percentile(npb, 95)), float(npb.max()), sustain,
        burst_max, burst_mean, burst_ratio,
        chord3, chord4, conc_max, conc_mean,
        travel, float(d4.mean() / d1max), float(d8.mean() / d1max),
    ], dtype=np.float32)
    return out

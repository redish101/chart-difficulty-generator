/** Feature extraction, ported 1:1 from src/data.py (chart_cont / chart_global / chart_aggregate). */

import type { Notes } from "./chart";

export const N_CONT = 10;
export const N_GLOBAL = 46;

/** first index with a[i] > v (numpy searchsorted side="right") */
function upperBound(a: number[], v: number): number {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (a[mid] <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function percentile(sorted: number[], q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function mean(a: number[]): number {
  if (a.length === 0) return 0;
  let s = 0;
  for (const v of a) s += v;
  return s / a.length;
}

function std(a: number[]): number {
  if (a.length === 0) return 0;
  const m = mean(a);
  let s = 0;
  for (const v of a) s += (v - m) * (v - m);
  return Math.sqrt(s / a.length);
}

function maxOf(a: number[]): number {
  let m = -Infinity;
  for (const v of a) if (v > m) m = v;
  return a.length === 0 ? 0 : m;
}

const round3 = (v: number) => Math.round(v * 1000) / 1000;
const round2 = (v: number) => Math.round(v * 100) / 100;

/** [n, 10] per-note continuous features, flattened row-major. */
export function chartCont(notes: Notes, duration: number): Float32Array {
  const n = notes.n;
  const out = new Float32Array(n * N_CONT);
  const dur = Math.max(duration, 1e-3);
  const t = notes.t;
  const count = (winMs: number): number[] => {
    const c = new Array<number>(n);
    for (let i = 0; i < n; i += 1) {
      const hi = upperBound(t, t[i] + winMs);
      // lo = searchsorted(t, t[i] - winMs, "left"); t is sorted so this is a lower bound
      let lo = 0;
      let h = i + 1;
      const target = t[i] - winMs;
      while (lo < h) {
        const mid = (lo + h) >> 1;
        if (t[mid] < target) lo = mid + 1;
        else h = mid;
      }
      c[i] = hi - lo;
    }
    return c;
  };
  const cnt05 = count(500).map((v) => Math.log1p(v) / 4);
  const cnt1 = count(1000).map((v) => Math.log1p(v) / 4.5);
  const chord = count(30).map((v) => Math.log1p(v) / 2);

  for (let i = 0; i < n; i += 1) {
    const dt = i === 0 ? 0 : (t[i] - t[i - 1]) / 1000;
    const dtNext = i === n - 1 ? 0 : (t[i + 1] - t[i]) / 1000;
    const x = Math.min(9, Math.max(-9, notes.x[i])) / 4.5;
    const hold = Math.log1p(Math.min(4000, Math.max(0, notes.hold[i])) / 100);
    const speed = Math.log1p(Math.min(10, Math.max(0, notes.speed[i])));
    const floor = notes.floor[i];
    const floorN = (Math.sign(floor) * Math.log1p(Math.abs(floor))) / 5;
    const relT = Math.min(1, Math.max(0, t[i] / 1000 / dur));
    const o = i * N_CONT;
    out[o] = Math.log1p(Math.min(5, Math.max(0, dt)) * 20);
    out[o + 1] = x;
    out[o + 2] = hold;
    out[o + 3] = speed;
    out[o + 4] = floorN;
    out[o + 5] = relT;
    out[o + 6] = cnt05[i];
    out[o + 7] = cnt1[i];
    out[o + 8] = chord[i];
    out[o + 9] = Math.log1p(Math.min(5, Math.max(0, dtNext)) * 20);
  }
  return out;
}

/** 41 chart-level features (the tier one-hot is appended separately). */
export function chartGlobalBase(notes: Notes, meta: number[]): number[] {
  const n = notes.n;
  const duration = Math.max(meta[3], 1e-3);
  if (n === 0) return new Array(N_GLOBAL).fill(0);

  const t = notes.t.map((v) => v / 1000);
  const x = notes.x;
  const hold = notes.hold.map((v) => v / 1000);
  const types = notes.type;

  const ratio = (code: number): number => types.filter((v) => v === code).length / n;

  const windowDensity = (w: number): number[] => {
    const d = new Array<number>(n);
    for (let i = 0; i < n; i += 1) {
      const idx = upperBound(t, t[i] + w);
      d[i] = (idx - i) / w;
    }
    return d;
  };
  const d05 = windowDensity(0.5);
  const d1 = windowDensity(1);
  const d2 = windowDensity(2);

  const holds = hold.filter((v) => v > 0);

  // chord sizes per unique timestamp
  const chordCounts = new Map<number, number>();
  const chordMax = new Map<number, number>();
  for (let i = 0; i < n; i += 1) {
    const k = round3(t[i]);
    chordCounts.set(k, (chordCounts.get(k) ?? 0) + 1);
    const prev = chordMax.get(k);
    chordMax.set(k, prev === undefined ? x[i] : Math.max(prev, x[i]));
  }
  const counts = [...chordCounts.values()];
  // mirrors numpy: spread starts at 0, max.at(x), then min.at(-x)
  const spreads: number[] = [];
  for (const [k, c] of chordCounts) {
    // numpy: spread starts at 0, so maximum.at() clamps negatives to 0 before
    // minimum.at(-x) takes over.
    const mx = chordMax.get(k) ?? 0;
    spreads.push(c > 1 ? Math.min(Math.max(0, mx), -mx) : 0);
  }

  const ev = [0, 1, 2, 3].map((i) => meta[4 + i] / duration);

  const rotE = meta[9];
  const rotD = meta[11];
  const movE = meta[8];
  const movD = meta[12];
  const motion = [
    rotE / duration,
    rotE / Math.max(rotD, 0.1),
    meta[10],
    Math.log1p(movE) / 6,
    movE / Math.max(movD, 0.1),
    Math.min(rotD / duration, 5),
    Math.min(movD / duration, 5),
  ];

  const dx: number[] = [];
  const dtS: number[] = [];
  for (let i = 1; i < n; i += 1) {
    dx.push(x[i] - x[i - 1]);
    dtS.push(t[i] - t[i - 1]);
  }
  const closeIdx: number[] = [];
  for (let i = 0; i < dtS.length; i += 1) {
    if (dtS[i] > 0 && dtS[i] < 0.25) closeIdx.push(i);
  }
  let rev = 0;
  let hand = 0;
  let jack = 0;
  let jump = 0;
  let stepMean = 0;
  if (closeIdx.length >= 4) {
    const ddx = closeIdx.map((i) => dx[i]);
    stepMean = mean(ddx.map((v) => Math.abs(v)));
    let reverses = 0;
    for (let i = 1; i < ddx.length; i += 1) {
      if (Math.sign(ddx[i - 1]) * Math.sign(ddx[i]) < 0) reverses += 1;
    }
    rev = reverses / (ddx.length - 1);
    let switches = 0;
    for (const i of closeIdx) if (Math.sign(x[i]) !== Math.sign(x[i + 1])) switches += 1;
    hand = switches / closeIdx.length;
    jack = closeIdx.filter((i) => Math.abs(dx[i]) < 0.6).length / closeIdx.length;
    jump = closeIdx.filter((i) => Math.abs(dx[i]) > 2).length / closeIdx.length;
  }

  const uniqX = new Set(x.map(round2)).size / n;

  return [
    Math.log1p(n),
    duration,
    n / duration,
    meta[0],
    meta[1],
    meta[2] / duration,
    ratio(3),
    ratio(4),
    ratio(1),
    ratio(2),
    maxOf(d05),
    maxOf(d1),
    maxOf(d2),
    percentile([...d1].sort((a, b) => a - b), 0.95),
    mean(d1),
    std(x),
    uniqX,
    mean(counts),
    maxOf(counts),
    holds.length ? mean(holds) : 0,
    holds.length ? Math.max(...holds) : 0,
    mean(notes.speed),
    Math.max(...notes.speed),
    ...ev,
    ...motion,
    mean(spreads),
    Math.max(0, ...spreads),
    jack,
    jump,
    stepMean,
    rev,
    hand,
  ];
}

const TIERS = ["EZ", "HD", "IN", "AT"] as const;
export type Tier = (typeof TIERS)[number] | "unknown";

/**
 * One-hot over (EZ, HD, IN, AT, unknown). The chart file is named after its
 * tier, so it is available at prediction time and splits one 0.5-18.0
 * regression into four much narrower ones.
 */
export function tierOnehot(tier?: string | null): number[] {
  const out = [0, 0, 0, 0, 0];
  const i = tier ? TIERS.indexOf(tier.toUpperCase() as (typeof TIERS)[number]) : -1;
  out[i < 0 ? 4 : i] = 1;
  return out;
}

/** 46 chart-level features (41 + tier one-hot). */
export function chartGlobal(notes: Notes, meta: number[], tier?: string | null): number[] {
  return [...chartGlobalBase(notes, meta), ...tierOnehot(tier)];
}

/** 46 global + 40 distribution features = 86. */
export function chartAggregate(notes: Notes, meta: number[], tier?: string | null): number[] {
  const g = chartGlobal(notes, meta, tier);
  const cont = chartCont(notes, meta[3]);
  const n = notes.n;
  const agg: number[] = [];
  for (const stat of ["mean", "std", "p95", "max"] as const) {
    for (let c = 0; c < N_CONT; c += 1) {
      const col: number[] = [];
      for (let i = 0; i < n; i += 1) col.push(cont[i * N_CONT + c]);
      if (stat === "mean") agg.push(mean(col));
      else if (stat === "std") agg.push(std(col));
      else if (stat === "max") agg.push(maxOf(col));
      else agg.push(percentile([...col].sort((a, b) => a - b), 0.95));
    }
  }
  return [...g, ...agg];
}

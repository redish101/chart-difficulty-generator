/** Browser inference: ONNX transformers + GBDT trees + ridge stack, all client side. */

import * as ort from "onnxruntime-web/wasm";

import type { RawChart } from "./chart";
import { parseChart } from "./chart";
import { N_CONT, N_GLOBAL, chartAggregate, chartCont, chartGlobal } from "./features";
import { Gbdt, type GbdtMeta } from "./trees";

export interface LoadState {
  msg: string;
  loaded: number;
  total: number;
  done?: boolean;
}

export interface NetMeta {
  tag: string;
  file: string;
  bytes?: number;
  n_cont: number;
  n_global: number;
  y_mean: number;
  y_std: number;
  glob_mean: number[];
  glob_std: number[];
}

export interface Meta {
  total_bytes?: number;
  window: number;
  stride: number;
  weights: number[];
  intercept: number;
  feature_names: string[];
  nets: NetMeta[];
  gbdts: GbdtMeta[];
  n_cont: number;
  n_global: number;
  metrics?: {
    val?: { mae: number };
    test?: { mae: number; rmse: number; r2: number; spearman: number };
  };
}

export interface ModelDetail {
  window_mean?: number;
  hardest_window?: number;
  prediction?: number;
}

export interface Prediction {
  difficulty: number;
  spread: number;
  notes: number;
  duration: number;
  bpm: number;
  nps: number;
  windows: number;
  models: Record<string, ModelDetail>;
}

const BASE = import.meta.env.BASE_URL;

// Single thread keeps the wasm build small and works without COOP/COEP headers,
// which GitHub Pages does not let us set.
ort.env.wasm.numThreads = 1;
// The wasm runtime is bundled by vite next to the JS chunk, so ort resolves it
// relative to the module URL; no CDN and no extra copy step.

function windowStarts(length: number, window: number, stride: number): number[] {
  if (length <= window) return [0];
  const starts: number[] = [];
  for (let s = 0; s + window <= length; s += stride) starts.push(s);
  if (starts[starts.length - 1] !== length - window) starts.push(length - window);
  return starts;
}

/**
 * Run one transformer over every sliding window of a chart.
 * Returns mean/max of the window predictions, in difficulty units.
 */
async function runNet(
  session: ort.InferenceSession,
  net: NetMeta,
  notes: ReturnType<typeof parseChart>["notes"],
  cont: Float32Array,
  glob: number[],
  window: number,
  stride: number,
): Promise<[number, number]> {
  const starts = windowStarts(notes.n, window, stride);
  const batch = starts.length;
  const T = Math.min(window, notes.n);

  const types = new BigInt64Array(batch * T);
  const conts = new Float32Array(batch * T * N_CONT);
  const lines = new BigInt64Array(batch * T);
  const sides = new BigInt64Array(batch * T);
  const globs = new Float32Array(batch * N_GLOBAL);
  const masks = new Uint8Array(batch * T);

  const gz = new Float32Array(N_GLOBAL);
  for (let i = 0; i < N_GLOBAL; i += 1) {
    gz[i] = (glob[i] - net.glob_mean[i]) / net.glob_std[i];
  }

  for (let b = 0; b < batch; b += 1) {
    const start = starts[b];
    const n = Math.min(window, notes.n - start);
    globs.set(gz, b * N_GLOBAL);
    for (let i = 0; i < n; i += 1) {
      const src = start + i;
      types[b * T + i] = BigInt(notes.type[src]);
      lines[b * T + i] = BigInt(Math.min(31, Math.max(0, notes.line[src])));
      sides[b * T + i] = BigInt(Math.min(1, Math.max(0, notes.side[src])));
      masks[b * T + i] = 1;
      for (let c = 0; c < N_CONT; c += 1) {
        conts[(b * T + i) * N_CONT + c] = cont[src * N_CONT + c];
      }
    }
  }

  const feeds: Record<string, ort.Tensor> = {
    type: new ort.Tensor("int64", types, [batch, T]),
    cont: new ort.Tensor("float32", conts, [batch, T, N_CONT]),
    line: new ort.Tensor("int64", lines, [batch, T]),
    side: new ort.Tensor("int64", sides, [batch, T]),
    glob: new ort.Tensor("float32", globs, [batch, N_GLOBAL]),
    mask: new ort.Tensor("bool", masks, [batch, T]),
  };
  const out = (await session.run(feeds)).pred.data as Float32Array;
  let sum = 0;
  let max = -Infinity;
  for (let i = 0; i < batch; i += 1) {
    const v = out[i] * net.y_std + net.y_mean;
    sum += v;
    if (v > max) max = v;
  }
  return [sum / batch, max];
}

export class Predictor {
  private readonly meta: Meta;
  private readonly sessions: ort.InferenceSession[];
  private readonly gbdts: Gbdt[];

  private constructor(meta: Meta, sessions: ort.InferenceSession[], gbdts: Gbdt[]) {
    this.meta = meta;
    this.sessions = sessions;
    this.gbdts = gbdts;
  }

  static async load(onProgress?: (state: LoadState) => void): Promise<Predictor> {
    const push = (msg: string, loaded: number, total: number, done = false) =>
      onProgress?.({ msg, loaded, total, done });

    push("读取模型清单…", 0, 1);
    const meta = (await (await fetch(BASE + "model/meta.json")).json()) as Meta;
    const total = meta.total_bytes ?? 0;
    let loaded = 0;

    const download = async (file: string, msg: string): Promise<ArrayBuffer> => {
      const res = await fetch(BASE + "model/" + file);
      if (!res.ok) throw new Error(file + " 下载失败（HTTP " + res.status + "）");
      if (!res.body) {
        const buf = await res.arrayBuffer();
        loaded += buf.byteLength;
        push(msg, loaded, total);
        return buf;
      }
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;
        chunks.push(value);
        got += value.byteLength;
        loaded += value.byteLength;
        push(msg, loaded, total);
      }
      const out = new Uint8Array(got);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out.buffer;
    };

    const sessions: ort.InferenceSession[] = [];
    for (const net of meta.nets) {
      const buf = await download(net.file, "下载 " + net.tag + "…");
      push("编译 " + net.tag + "…", loaded, total);
      sessions.push(
        await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ["wasm"] }),
      );
    }
    const gbdts: Gbdt[] = [];
    for (const g of meta.gbdts) {
      const buf = await download(g.file, "下载 " + g.tag + "…");
      gbdts.push(new Gbdt(g, buf));
    }
    push("模型就绪", total || 1, total || 1, true);
    return new Predictor(meta, sessions, gbdts);
  }

  get metrics(): Meta["metrics"] {
    return this.meta.metrics;
  }

  async predict(chart: RawChart, tier?: string | null): Promise<Prediction> {
    const { notes, meta: cm } = parseChart(chart);
    if (notes.n < 8) throw new Error("谱面音符不足 8 个，无法预测");
    const duration = cm[3];
    const cont = chartCont(notes, duration);
    const glob = chartGlobal(notes, cm, tier);

    const feats: number[] = [];
    const models: Record<string, ModelDetail> = {};
    for (let i = 0; i < this.meta.nets.length; i += 1) {
      const net = this.meta.nets[i];
      const [meanWindow, hardest] = await runNet(
        this.sessions[i],
        net,
        notes,
        cont,
        glob,
        this.meta.window,
        this.meta.stride,
      );
      feats.push(meanWindow, hardest);
      models[net.tag] = {
        window_mean: Number(meanWindow.toFixed(3)),
        hardest_window: Number(hardest.toFixed(3)),
      };
    }

    for (let i = 0; i < this.meta.gbdts.length; i += 1) {
      const g = this.meta.gbdts[i];
      const x = g.kind === "glob41" ? glob : chartAggregate(notes, cm, tier);
      const value = this.gbdts[i].predict(x);
      feats.push(value);
      models[g.tag] = { prediction: Number(value.toFixed(3)) };
    }

    let pred = this.meta.intercept;
    for (let i = 0; i < feats.length; i += 1) pred += feats[i] * this.meta.weights[i];

    const netMeans = this.meta.nets.map((n) => models[n.tag].window_mean ?? 0);
    const m = mean(netMeans);
    const spread = Math.sqrt(mean(netMeans.map((v) => (v - m) * (v - m))));
    const starts = windowStarts(notes.n, this.meta.window, this.meta.stride);

    return {
      difficulty: Math.round(pred * 100) / 100,
      spread: Math.round(spread * 1000) / 1000,
      notes: notes.n,
      duration: Math.round(duration * 10) / 10,
      bpm: cm[0],
      nps: duration > 0 ? Math.round((notes.n / duration) * 10) / 10 : 0,
      windows: starts.length,
      models,
    };
  }
}

function mean(a: number[]): number {
  let s = 0;
  for (const v of a) s += v;
  return a.length ? s / a.length : 0;
}

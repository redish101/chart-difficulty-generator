/** HistGradientBoosting evaluation from the flat node arrays written by src/export_web.py. */

export interface GbdtMeta {
  tag: string;
  file: string;
  kind: "glob41" | "glob81";
  trees: number;
  nodes: number;
  baseline: number;
}

export class Gbdt {
  private readonly trees: number;
  private readonly baseline: number;
  private readonly roots: Int32Array;
  private readonly feature: Int32Array;
  private readonly left: Int32Array;
  private readonly right: Int32Array;
  private readonly threshold: Float32Array;
  private readonly value: Float32Array;
  private readonly leaf: Uint8Array;
  private readonly missingLeft: Uint8Array;

  constructor(meta: GbdtMeta, buffer: ArrayBuffer) {
    const m = meta.nodes;
    this.trees = meta.trees;
    this.baseline = meta.baseline;
    let o = 8;
    this.roots = new Int32Array(buffer, o, this.trees + 1);
    o += 4 * (this.trees + 1);
    this.feature = new Int32Array(buffer, o, m);
    this.left = new Int32Array(buffer, o + 4 * m, m);
    this.right = new Int32Array(buffer, o + 8 * m, m);
    o += 12 * m;
    this.threshold = new Float32Array(buffer, o, m);
    this.value = new Float32Array(buffer, o + 4 * m, m);
    o += 8 * m;
    this.leaf = new Uint8Array(buffer, o, m);
    this.missingLeft = new Uint8Array(buffer, o + m, m);
  }

  predict(x: ArrayLike<number>): number {
    let total = this.baseline;
    for (let t = 0; t < this.trees; t += 1) {
      let node = this.roots[t];
      while (this.leaf[node] === 0) {
        const v = x[this.feature[node]];
        const goLeft = Number.isNaN(v)
          ? this.missingLeft[node] !== 0
          : v <= this.threshold[node];
        node = goLeft ? this.left[node] : this.right[node];
      }
      total += this.value[node];
    }
    return total;
  }
}

import { useCallback, useEffect, useRef, useState } from "react";

import type { RawChart } from "./lib/chart";
import { Predictor, type Prediction } from "./lib/model";

const MODEL_LABELS: Record<string, string> = {
  fix42: "Transformer · d128 × 4（seed 42）",
  fix2024: "Transformer · d96 × 3（seed 2024）",
  fix7: "Transformer · d96 × 3（seed 7）",
  hgb41: "GBDT · 41 features",
  hgb81: "GBDT · 81 features",
};

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
    </div>
  );
}

let predictorPromise: Promise<Predictor> | null = null;

export default function App() {
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadMsg, setLoadMsg] = useState("加载模型…");
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [fileName, setFileName] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const predictorRef = useRef<Predictor | null>(null);
  const [metrics, setMetrics] = useState<Predictor["metrics"]>(undefined);

  useEffect(() => {
    if (!predictorPromise) {
      predictorPromise = Predictor.load((msg, done) => {
        setLoadMsg(msg);
        if (done) setLoading(false);
      });
    }
    predictorPromise
      .then((p) => {
        predictorRef.current = p;
        setMetrics(p.metrics);
        setLoading(false);
      })
      .catch((e: Error) => {
        setLoading(false);
        setError("模型加载失败：" + e.message);
      });
  }, []);

  const predict = useCallback(async (file: File) => {
    setBusy(true);
    setError(null);
    setResult(null);
    setFileName(file.name);
    try {
      const text = await file.text();
      let chart: RawChart;
      try {
        chart = JSON.parse(text) as RawChart;
      } catch {
        throw new Error("不是合法的 JSON 文件");
      }
      if (!chart || !Array.isArray(chart.judgeLineList)) {
        throw new Error("这不是 Phigros 谱面：缺少 judgeLineList");
      }
      const predictor = predictorRef.current;
      if (!predictor) throw new Error("模型还没加载好，请稍候");
      setResult(await predictor.predict(chart));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer.files?.[0];
      if (file) void predict(file);
    },
    [predict],
  );

  const title = busy
    ? "正在推理…"
    : loading
      ? loadMsg
      : dragging
        ? "松开鼠标即可载入"
        : "把谱面 JSON 拖到这里";

  const mae = metrics?.test?.mae ?? 0.823;
  const spearman = metrics?.test?.spearman ?? 0.976;

  return (
    <>
      <header className="page-header">
        <div className="wrap">
          <h1>Phigros 定数预测</h1>
          <p className="tagline">上传谱面 JSON，在浏览器里直接算出定数。</p>
        </div>
      </header>

      <main className="wrap content">
        <section className="card">
          <h2>上传谱面</h2>
          <p className="muted">
            选择 <code>judgeLineList</code> 格式的谱面文件（官方 <code>EZ.json</code> /{" "}
            <code>HD.json</code> / <code>IN.json</code> / <code>AT.json</code>，或 Phira 的 RPE
            谱面）。文件和推理都在你的浏览器里完成，不会上传到任何服务器。
          </p>
          <div
            className={"dropzone" + (dragging ? " dragging" : "")}
            onClick={() => !loading && inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
            }}
          >
            <div className="dropzone-title">{title}</div>
            <div className="muted small">
              {loading ? "首次打开需要下载约 9 MB 模型" : "或点击选择文件"}
            </div>
            <input
              ref={inputRef}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void predict(file);
                e.target.value = "";
              }}
            />
          </div>
          {fileName ? <p className="muted small">当前文件：{fileName}</p> : null}
          {error ? <div className="alert error">{error}</div> : null}
        </section>

        {result ? (
          <section className="card">
            <h2>预测结果</h2>
            <div className="verdict">
              <div className="difficulty">{result.difficulty.toFixed(2)}</div>
              <div className="verdict-side">
                <div className="label-pill">定数</div>
                <p className="muted small">
                  模型间标准差 {result.spread.toFixed(2)}
                  {result.spread < 0.25 ? "（一致）" : result.spread < 0.5 ? "（略有分歧）" : "（分歧较大）"}
                </p>
              </div>
            </div>

            <div className="stats">
              <Stat label="音符数" value={result.notes} />
              <Stat label="时长" value={result.duration.toFixed(1) + " s"} />
              <Stat label="BPM" value={Math.round(result.bpm)} />
              <Stat label="NPS" value={result.nps.toFixed(1)} />
              <Stat label="窗口数" value={result.windows} />
            </div>

            <h3>各模型</h3>
            <table className="table">
              <thead>
                <tr>
                  <th>模型</th>
                  <th>窗口均值</th>
                  <th>最难窗口</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(result.models).map(([name, m]) => (
                  <tr key={name}>
                    <td>{MODEL_LABELS[name] ?? name}</td>
                    <td className="num">
                      {(m.window_mean ?? m.prediction ?? 0).toFixed(2)}
                    </td>
                    <td className="num">
                      {m.hardest_window !== undefined ? m.hardest_window.toFixed(2) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ) : null}

        <section className="card">
          <h2>关于</h2>
          <p>
            模型在 1062 张官方谱面上训练，按歌曲分组划分，测试集平均绝对误差{" "}
            <strong>{mae.toFixed(3)}</strong> 定数，排序相关（Spearman）{spearman.toFixed(3)}。
          </p>
          <p className="muted small">
            模型组合：Transformer × 3（ONNX Runtime Web）+ GBDT × 2（树在 JS 里遍历）+ Ridge 堆叠。
            页面是纯静态的，推理全部在浏览器内完成，可以直接部署到 GitHub Pages。
          </p>
        </section>
      </main>

      <footer className="page-footer">
        <div className="wrap">
          <span>chart-difficulty-generator</span>
          <span className="dot">•</span>
          <span>纯前端 · 本地推理</span>
          <span className="dot">•</span>
          <span>仅供研究，定数以官方为准</span>
        </div>
      </footer>
    </>
  );
}

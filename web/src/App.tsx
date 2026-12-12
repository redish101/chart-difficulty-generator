import { useCallback, useEffect, useRef, useState } from "react";

import type { RawChart } from "./lib/chart";
import type { Tier } from "./lib/features";
import { Predictor, type Prediction } from "./lib/model";

const MODEL_LABELS: Record<string, string> = {
  tier42: "Transformer · d128 × 4（seed 42）",
  tier2024: "Transformer · d96 × 3（seed 2024）",
  tier7: "Transformer · d128 × 4（seed 7）",
  gbdt1: "GBDT · 86 特征（1）",
  gbdt2: "GBDT · 86 特征（2）",
  gbdt3: "GBDT · 86 特征（3）",
  gbdt4: "GBDT · 86 特征（4）",
};

/** Official charts are named IN.json / AT.json, so the tier is usually in the file name. */
function detectTier(name: string): Tier {
  const stem = name.replace(/\.json$/i, "").toUpperCase();
  if (stem === "EZ" || stem === "HD" || stem === "IN" || stem === "AT") return stem;
  const m = /(?:^|[._-])(EZ|HD|IN|AT)(?:[._-]|$)/i.exec(name);
  return m ? (m[1].toUpperCase() as Tier) : "unknown";
}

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
  const [progress, setProgress] = useState({ loaded: 0, total: 0 });
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [fileName, setFileName] = useState("");
  const [tier, setTier] = useState<Tier>("unknown");
  const chartRef = useRef<RawChart | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const predictorRef = useRef<Predictor | null>(null);
  const [metrics, setMetrics] = useState<Predictor["metrics"]>(undefined);

  useEffect(() => {
    if (!predictorPromise) {
      predictorPromise = Predictor.load((s) => {
        setLoadMsg(s.msg);
        setProgress({ loaded: s.loaded, total: s.total });
        if (s.done) setLoading(false);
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
      const t = detectTier(file.name);
      setTier(t);
      chartRef.current = chart;
      setResult(await predictor.predict(chart, t));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  const onTierChange = useCallback(async (value: Tier) => {
    setTier(value);
    const chart = chartRef.current;
    const predictor = predictorRef.current;
    if (!chart || !predictor) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await predictor.predict(chart, value));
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

  const pct = progress.total > 0 ? Math.min(100, Math.round((progress.loaded / progress.total) * 100)) : 0;
  const mae = metrics?.test?.mae ?? 0.563;
  const spearman = metrics?.test?.spearman ?? 0.988;

  return (
    <>
      <header className="page-header">
        <div className="wrap">
          <h1>Phigros 定数预测</h1>
        </div>
      </header>

      <main className="wrap content">
        <section className="card">
          <h2>上传谱面</h2>
          <p className="muted">
            选择 <code>judgeLineList</code> 格式的谱面文件（官方 <code>EZ.json</code> /{" "}
            <code>HD.json</code> / <code>IN.json</code> / <code>AT.json</code>，或 Phira 的 RPE
            谱面）。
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
            {loading ? (
              <div className="progress">
                <div className="progress-bar" style={{ width: pct + "%" }} />
              </div>
            ) : null}
            <div className="muted small">
              {loading ? pct + "%（首次打开约 6 MB）" : "或点击选择文件"}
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
          {chartRef.current ? (
            <div className="tier-row">
              <label htmlFor="tier">难度档</label>
              <select
                id="tier"
                value={tier}
                onChange={(e) => void onTierChange(e.target.value as Tier)}
              >
                <option value="EZ">EZ</option>
                <option value="HD">HD</option>
                <option value="IN">IN</option>
                <option value="AT">AT</option>
                <option value="unknown">未知</option>
              </select>
              <span className="muted small">
                模型按档位分开回归（EZ 高不过 10，AT 起于 13）；换档会重新推理。
              </span>
            </div>
          ) : null}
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
            这个页面把谱面直接映射到定数。模型用官方资源包里的 1062 张谱面训练（329 首歌的
            EZ/HD/IN/AT，定数取自 <code>difficulty.tsv</code>），按歌曲分组划分，同一首歌的不同难度
            不会同时落在训练集和测试集。测试集 111 张，平均绝对误差{" "}
            <strong>{mae.toFixed(3)}</strong> 定数，Spearman {spearman.toFixed(3)}。
          </p>
          <p>
            推理分两族：note 序列（时间、类型、横坐标、hold 时长、速度、所在判定线）按 512 note
            切窗，送进三个 Transformer 滑窗取均值；86 维整谱统计量（多尺度密度、键型分布、判定线
            运动）训四个深浅不同的 GBDT。谱面文件名本身就写着难度档（EZ/HD/IN/AT），把它做成
            one-hot 喂给两族，等于把 0.5–18.0 的回归切成四段窄区间。两族按 6:4 加权，族内按验证集
            误差分配——在只有 100 张谱的验证集上拟合整套权重会过拟合。
          </p>
          <p>
            局限也说清楚：定数由谱师人工评定，同一张谱不同人可能差 0.2–0.5；训练数据只有官方谱面，
            玩家自制谱（比如 flick 占比很高）容易被高估；最终定数以官方为准。
          </p>
        </section>
      </main>

      <footer className="page-footer">
        <div className="wrap">
          <a href="https://github.com/redish101/chart-difficulty-generator">
            redish101/chart-difficulty-generator
          </a>
        </div>
      </footer>
    </>
  );
}

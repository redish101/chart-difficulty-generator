import { useCallback, useEffect, useRef, useState } from "react";

const MODEL_LABELS = {
  "v2a": "Transformer · v2a",
  "seed42": "Transformer · seed42",
  "seed7": "Transformer · seed7",
  "hgb41": "GBDT · 41 features",
  "hgb81": "GBDT · 81 features",
};

function Stat({ label, value, hint }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {hint ? <div className="stat-hint">{hint}</div> : null}
    </div>
  );
}

export default function App() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [fileName, setFileName] = useState("");
  const [health, setHealth] = useState(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const predict = useCallback(async (file) => {
    setBusy(true);
    setError(null);
    setResult(null);
    setFileName(file.name);
    try {
      const text = await file.text();
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: text,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `请求失败（HTTP ${res.status}）`);
      setResult(data);
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  const onDrop = useCallback(
    (e) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer.files?.[0];
      if (file) predict(file);
    },
    [predict]
  );

  return (
    <>
      <header className="page-header">
        <div className="wrap">
          <h1>Phigros 定数预测</h1>
          <p className="tagline">
            上传谱面 JSON，用谱面序列本身预估难度定数。
          </p>
        </div>
      </header>

      <main className="wrap content">
        <section className="card">
          <h2>上传谱面</h2>
          <p className="muted">
            选择 <code>judgeLineList</code> 格式的谱面文件（<code>EZ.json</code> /
            <code>HD.json</code> / <code>IN.json</code> / <code>AT.json</code>），文件不会离开本机。
          </p>
          <div
            className={`dropzone${dragging ? " dragging" : ""}`}
            onClick={() => inputRef.current?.click()}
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
            <div className="dropzone-title">
              {busy ? "正在推理…" : dragging ? "松开鼠标即可上传" : "把谱面 JSON 拖到这里"}
            </div>
            <div className="muted small">或点击选择文件</div>
            <input
              ref={inputRef}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) predict(file);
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
              <Stat label="时长" value={`${result.duration.toFixed(1)} s`} />
              <Stat label="BPM" value={Math.round(result.bpm)} />
              <Stat label="NPS" value={result.nps.toFixed(1)} />
              <Stat label="窗口数" value={result.windows} />
            </div>

            {result.models ? (
              <>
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
                        <td>{MODEL_LABELS[name] || name}</td>
                        <td className="num">
                          {m.window_mean !== undefined ? m.window_mean.toFixed(2) : m.prediction.toFixed(2)}
                        </td>
                        <td className="num">
                          {m.hardest_window !== undefined ? m.hardest_window.toFixed(2) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            ) : null}
          </section>
        ) : null}

        <section className="card">
          <h2>关于</h2>
          <p>
            模型在 1062 张官方谱面上训练，按歌曲分组划分，测试集平均绝对误差{" "}
            <strong>{health?.metrics?.test?.mae?.toFixed(3) ?? "0.823"}</strong> 定数，
            排序相关（Spearman）{(health?.metrics?.test?.spearman ?? 0.976).toFixed(3)}。
          </p>
          <p className="muted small">
            {health?.stack ? `模型组合：${health.stack}` : "Transformer × 3 + GBDT × 2 + Ridge 堆叠"}
          </p>
        </section>
      </main>

      <footer className="page-footer">
        <div className="wrap">
          <span>chart-difficulty-generator</span>
          <span className="dot">•</span>
          <span>PyTorch · Apple MPS</span>
          <span className="dot">•</span>
          <span>仅供研究，定数以官方为准</span>
        </div>
      </footer>
    </>
  );
}

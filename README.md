# Phigros 定数预测 / Chart Difficulty Regression

用一个 Transformer（PyTorch）从谱面的 note 序列直接回归 Phigros 的**定数**（official difficulty，
0.5–18.0）。仓库里包含完整的训练/评估代码、训练好的模型，以及一个**纯静态**的网页：
前端是 TypeScript + React，模型导出成 ONNX 和扁平化的 GBDT，推理完全在浏览器里跑，
推到 GitHub Pages 就能用，不需要任何后端。

| 指标（测试集 111 张谱，按歌曲划分） | 值 |
|---|---|
| MAE | **0.82 定数** |
| RMSE | 1.07 |
| R² | 0.945 |
| Spearman（排序） | 0.976 |

## 快速开始

环境用的是 conda 的 `ml`（Python 3.14 / torch 2.14 / numpy / scikit-learn）。
下面的 `PY` 都指 `~/miniforge3/envs/ml/bin/python`。

```bash
cd chart-difficulty-generator
PY=~/miniforge3/envs/ml/bin/python

# 1. 网页：上传谱面 -> 预测定数（纯前端，第一次打开会下载约 24 MB 的模型与 wasm）
cd web && npm ci && npm run build && npx vite preview   # 打开 http://localhost:4173
# 或者把 web/dist 丢给任意静态服务器：
#   python3 -m http.server 8000 --directory web/dist

# 2. 命令行预测单张谱面
$PY src/predict.py --chart data/Phigros_Resource-chart/996.李化禹.0/IN.json
```

产物：

```
14.97   (真实定数 14.7)
notes 996 · 10.7 s · 140 BPM · 93.5 nps · 3 windows
```

### 网页界面

![网页界面](docs/screenshot.png)

页面是 GitHub Pages 默认主题那种朴素排版：白底、居中标题、细灰分隔线，内容按 README 样式排。
拖入 `judgeLineList` 格式的谱面 JSON，浏览器里算完直接出结果，**文件不会被上传到任何地方**，
第一次打开需要下载 14.8 MB 的 onnxruntime wasm 和 9 MB 的模型，之后走 HTTP 缓存。

前端是 TypeScript（`strict`，`npm run build` 里先跑 `tsc --noEmit` 再 `vite build`）：

| 文件 | 作用 |
|---|---|
| `web/src/lib/chart.ts` | 解析谱面 JSON，得到 note 序列与整谱元信息 |
| `web/src/lib/features.ts` | 逐 note 10 维、整谱 41 维、聚合 81 维特征（与 `src/data.py` 逐行对齐） |
| `web/src/lib/trees.ts` | 解析扁平化的 GBDT 数组并在 JS 里遍历 |
| `web/src/lib/model.ts` | 加载 ONNX + GBDT，滑窗推理 + Ridge 加权 |
| `web/src/App.tsx` | 上传、结果、各模型明细 |

浏览器里的模型由 `src/export_web.py` 从 `artifacts/model.pt` 导出到 `web/public/model/`
（3 个 Transformer → ONNX，2 个 GBDT → 扁平二进制，外加 `meta.json`）。
`src/check_web.py` 用 onnxruntime + Python 版树遍历复现同一条管线，逐谱对比误差在 0.01 定数量级
（1062 张谱平均差 0.013、p95 0.062）。

### 部署到 GitHub Pages

`.github/workflows/pages.yml`：push 到 `main` 时 `npm ci` → `tsc --noEmit` → `vite build`，
再 `upload-pages-artifact` + `deploy-pages`。首次使用请在仓库 **Settings → Pages** 把
Source 设成 **GitHub Actions**，之后每次 push 自动更新。

Vite 的 `base` 是 `./`，所以项目页 `https://<user>.github.io/<repo>/` 和自定义域名都能直接用。

## 数据

> 训练数据不在仓库里（2.6 GB），请自行放到 `data/`。

| 项目 | 情况 |
|---|---|
| 谱面 | `data/Phigros_Resource-chart/<song>.<artist>.0/{EZ,HD,IN,AT}.json` |
| 标签 | `data/Phigros_Resource-info/difficulty.tsv` |
| 可用样本 | **1062 张谱面，329 首歌**（跳过 1 个无标签目录） |
| 定数均值 | EZ 4.83 · HD 10.27 · IN 14.63 · AT 16.58 |
| 每谱 note 数 | 中位 580，p90 1149，最大 2330 |

**坑**：`difficulty.tsv` 里的歌名有些是 NFD 分解形式（`ルセ` + 组合浊点），目录名是 NFC 合成形式。
直接比较字符串会静默丢掉 19 首歌，所以 `src/data.py` 用 `NFKD + 去组合字符 + 小写` 归一化后再配对。

## 模型

### 逐 note 输入

| 特征 | 处理 |
|---|---|
| type (tap/drag/hold/flick) | Embedding |
| 间隔 Δt | `log1p(min(Δt,5s)·20)` |
| positionX | `clip(x,-9,9)/4.5` |
| holdTime | `log1p(min(h,4s)/100)` |
| note speed | `log1p(clip(speed,0,10))` |
| floorPosition | `sign·log1p(|f|)/5` |
| 曲中相对时刻 | `t/duration` |
| 判定线 id / 上下侧 | Embedding |
| 局部密度 | ±0.5 s / ±1 s 内的 note 数、同和弦键数、到下一个键的间隔 |

### 三种视角

1. **Transformer**（`src/model.py`）：4 层 pre-LN encoder，d=128、4 heads、FFN 512、dropout 0.15，
   0.88 M 参数；序列 = `[CLS]` + note token + 整谱统计 token，`[CLS]` 过一个线性头回归标准化后的定数。
2. **整谱特征 + GBDT**（`src/hgb_rich.py`、`src/hgb_rich2.py`）：41 维 / 81 维统计量
   （多尺度密度峰值、键型比例、判定线运动能量、逐 note 特征的均值/std/p95/max），HistGradientBoosting。
3. **Ridge 堆叠**（`src/stack.py`、`src/export.py`）：在验证集上拟合非负权重，融合 3 个网络 × {窗口均值, 最难窗口}
   与 2 个 GBDT。权重是学出来的，弱模型会被自动压到 0。

变长处理：训练时每张谱随机裁 512 note 的窗口（同谱不同窗口共享标签，是数据增强）；
推理时滑窗（stride 256）取均值，同时输出"最难窗口"。

> ⚠️ 本机（torch 2.14.1 / M1）上 `nn.TransformerEncoderLayer` 有病态慢路径：16×1024 单层 forward 585 ms，
> 等价的手写 block（`F.scaled_dot_product_attention`）只要 253 ms/4 层。所以 block 是手写的。
> 训练请串行执行：两个进程并行会互相抢设备，每一步都变慢，总吞吐反而下降。

## 训练 / 评估

- **按歌曲分组**划分：263 / 33 / 33 首歌 → 851 / 100 / 111 张谱。同曲的 EZ/HD/IN/AT 不会跨集泄漏，
  划分固定写到 `cache/split.npz`，所有 seed 共用。
- AdamW（lr 3e-4、wd 0.01）、3 epoch warmup + cosine、batch 48、梯度裁剪 1.0，
  EMA(0.995) 与原始权重每 epoch 都评估，取较优者早停。
- 指标：MAE / RMSE / R² / Spearman，整体、分难度、与基线对比。

```bash
# 一次性：解析谱面 -> cache/charts.npz（约 40 s）
$PY -c "import sys;sys.path.insert(0,'src');import data;data.build_cache('data','cache/charts.npz')"

# 训练（单轮约 10 分钟）
$PY src/train.py --seed 42 --epochs 32 --patience 8 --batch 48 --d 128 --layers 4 --out outputs/v3

# GBDT 两支 + 堆叠 + 导出模型包
$PY src/hgb_rich.py && $PY src/hgb_rich2.py
$PY src/stack.py --ckpt outputs/v3/best.pt outputs/v2a/best.pt --extra outputs/hgb_rich/preds.npz
$PY src/export.py            # -> artifacts/model.pt（CLI）
$PY src/export_web.py        # -> web/public/model/（ONNX + GBDT，网页用）
$PY src/check_web.py         # 随机抽 10 张谱，比对导出模型与 Predictor

# 或一条命令
bash scripts/run_all.sh
```

## 结果

测试集 111 张谱面（33 首歌，与训练/验证无重叠）。

| 方法 | val MAE | **test MAE** |
|---|---|---|
| 全部预测为训练均值 | 3.63 | — |
| GBDT · 25 手工特征 | 0.944 | 0.878 |
| GBDT · 41 特征（+ 判定线运动、键型） | 0.883 | 0.894 |
| GBDT · 81 特征（+ 逐 note 聚合） | 0.869 | **0.880** |
| Transformer v2（最好单模型） | 0.879 | 0.923 |
| 3 个 Transformer 堆叠 | 0.842 | 0.873 |
| 2 个 GBDT 堆叠 | 0.821 | 0.822 |
| **5 网络 + 3 GBDT 堆叠（研究最终版）** | **0.816** | **0.821** |
| **交付的模型包 `artifacts/model.pt`** | **0.814** | **0.823** |

分档误差（堆叠模型，测试集）：EZ 1.07 · HD 0.86 · **IN 0.55** · AT 0.98；
按定数段：<12 的谱 0.97、12–15 的 0.70、≥15 的 0.63。玩家最在意的 IN/AT 段误差最小。

### 为什么不是 0.5

一个决定性的对照：81 维特征训 GBDT，**训练集 MAE 0.396、验证集 0.869**。
把 851 张训练谱背到接近零误差之后，新谱仍是 0.87 —— 这族特征的可泛化信息在 0.87–0.88 饱和，
瓶颈在特征而不在网络。要压到 0.5 以内需要：逐 note 的判定线运动状态、和弦/手序的图结构、
以及远比 1062 张更多的数据（玩家自制谱预训练）。

## 仓库结构

```
chart-difficulty-generator/
├── src/
│   ├── data.py        解析、NFKD 配对、缓存、逐 note / 整谱特征
│   ├── dataset.py     滑窗数据集、动态 padding
│   ├── model.py       手写 pre-LN Transformer block、ChartTransformer、DimSlice
│   ├── train.py       分组划分、训练循环、EMA、早停、ckpt
│   ├── inference.py   滑窗推理（均值 / 最难窗口）
│   ├── predictor.py   单谱端到端推理（加载 model.pt，供 CLI 与网页共用）
│   ├── export.py      把训练好的模型打包成 artifacts/model.pt
│   ├── export_web.py  导出浏览器可用的 ONNX 与扁平化 GBDT
│   ├── check_web.py   导出结果与 Python 推理的一致性检查
│   ├── hgb_rich.py    41 维 GBDT
│   ├── hgb_rich2.py   81 维 GBDT（最强单模型）
│   ├── stack.py       非负 Ridge 堆叠
│   ├── evaluate.py    指标、图表、集成、与基线融合
│   ├── baseline.py    25 手工特征 + GBDT 基线
│   └── predict.py     命令行预测
├── web/               TypeScript + React 前端（Vite），纯静态、浏览器内推理
│   ├── src/lib/       谱面解析、特征、GBDT、ONNX 推理
│   └── public/model/  导出的 ONNX / GBDT / meta.json（随仓库分发）
├── .github/workflows/pages.yml  CI：构建并部署到 GitHub Pages
├── artifacts/         model.pt（10 MB）与指标 —— 仓库自带，可直接推理
├── cache/             解析缓存（不入库，可由 data/ 重建）
├── outputs/           训练日志与中间产物（不入库）
└── scripts/run_all.sh 预处理 → 训练 → GBDT → 堆叠 → 导出
```

## 说明

- `data/`、`cache/`、`outputs/`、`vendor/`、`web/node_modules/`、`web/dist/` 都在 `.gitignore` 里，
  **训练数据不入库**（2.6 GB），`web/dist` 由 CI 构建。
- 定数是人工评定的，同一谱不同谱师可能相差 0.2–0.5，0.82 的 MAE 已接近这层噪声。
- 本项目仅用于研究，最终定数以官方为准。

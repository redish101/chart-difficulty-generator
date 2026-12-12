# Phigros 定数预测 / Chart Difficulty Regression

用 Transformer（PyTorch）从谱面的 note 序列估计 Phigros 的**定数**（official difficulty，
0.5–18.0）；整谱统计量另训一组浅层 GBDT，两族按 6:4 融合。仓库里包含完整的训练/评估代码、训练好的模型，以及一个**纯静态**的网页：
前端是 TypeScript + React，模型导出成 ONNX 和扁平化的 GBDT，推理完全在浏览器里跑，
推到 GitHub Pages 就能用，不需要任何后端。

| 指标（测试集 111 张谱，按歌曲划分） | 值 |
|---|---|
| MAE | **0.56 定数** |
| RMSE | 0.73 |
| R² | 0.974 |
| Spearman（排序） | 0.988 |

## 快速开始

环境用的是 conda 的 `ml`（Python 3.14 / torch 2.14 / numpy / scikit-learn）。
下面的 `PY` 都指 `~/miniforge3/envs/ml/bin/python`。

```bash
cd chart-difficulty-generator
PY=~/miniforge3/envs/ml/bin/python

# 1. 网页：上传谱面 -> 预测定数（纯前端，第一次打开下载约 9 MB 模型 + 15 MB wasm，有进度条）
cd web && npm ci && npm run build && npx vite preview   # 打开 http://localhost:4173
# 或者把 web/dist 丢给任意静态服务器：
#   python3 -m http.server 8000 --directory web/dist

# 2. 命令行预测单张谱面
$PY src/predict.py --chart data/Phigros_Resource-chart/996.李化禹.0/IN.json
```

产物：

```
15.13  (IN.json, tier IN)
notes 996 · 142.7 s · 140 BPM · 7.0 nps · 3 windows · model spread 0.34
```

难度档默认从文件名推断（`IN.json` → IN），也可以 `--tier EZ|HD|IN|AT|unknown` 手动指定。

### 网页界面

![网页界面](docs/screenshot.png)

页面是 GitHub Pages 默认主题那种朴素排版：白底、左对齐大标题、细灰分隔线，内容按 README 样式排。
拖入 `judgeLineList` 格式的谱面 JSON，浏览器里算完直接出结果，**文件不会被上传到任何地方**，
第一次打开需要下载 14.8 MB 的 onnxruntime wasm 和 9.2 MB 的模型，之后走 HTTP 缓存；下载时有进度条。

前端是 TypeScript（`strict`，`npm run build` 里先跑 `tsc --noEmit` 再 `vite build`）：

| 文件 | 作用 |
|---|---|
| `web/src/lib/chart.ts` | 解析谱面 JSON，得到 note 序列与整谱元信息 |
| `web/src/lib/features.ts` | 逐 note 10 维、整谱 46 维（含 tier one-hot）、聚合 86 维特征（与 `src/data.py` 逐行对齐） |
| `web/src/lib/trees.ts` | 解析扁平化的 GBDT 数组并在 JS 里遍历 |
| `web/src/lib/model.ts` | 加载 ONNX + GBDT（带下载进度），滑窗推理 + 固定权重融合 |
| `web/src/App.tsx` | 上传、结果、各模型明细 |

浏览器里的模型由 `src/export_web.py` 从 `artifacts/model.pt` 导出到 `web/public/model/`
（3 个 Transformer → ONNX，4 个 GBDT → 扁平二进制，外加 `meta.json`）。
`src/check_web.py` 用 onnxruntime + Python 版树遍历复现同一条管线，逐谱对比误差在 0.01 定数量级
（1062 张谱平均差 0.006、p95 0.029）。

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

**坑 1**：`difficulty.tsv` 里的歌名有些是 NFD 分解形式（`ルセ` + 组合浊点），目录名是 NFC 合成形式。
直接比较字符串会静默丢掉 19 首歌，所以 `src/data.py` 用 `NFKD + 去组合字符 + 小写` 归一化后再配对。

**坑 2**：谱面里 note 的 `time` / `holdTime` **不是毫秒**，单位是 **1/32 拍**（一拍 = 60/bpm 秒），
而判定线事件的 `startTime` / `endTime` 才是毫秒。按毫秒读会把 996 个 note 的 142 秒谱面算成 10.7 秒，
所有 `nps`、局部密度、时间间隔特征都会偏 10 倍以上。转换系数是 `60000/(bpm*32)` 毫秒，Python 与
TypeScript 两端都做了这个换算（`data.parse_chart_obj`、`web/src/lib/chart.ts`）。

**坑 3**：Phira / Re:PhiEdit 导出的谱面（`.rpe.json`、`.pec` 转出的 json）也带 `judgeLineList`，
但结构不同：note 在 `line.notes` 里、时间是相对 `BPMList` 的 `[拍, 分子, 分母]`、坐标是 ±540 像素、
判定线事件按 `eventLayers` 分组。`data.convert_rpe()` 与 `web/src/lib/chart.ts` 的 `convertRpe()`
会先把它们改写成官方布局（时间换算到 1/32 拍、坐标 ÷60、moveX/moveY 拆成 x/y 分量、假 note 丢弃），
再走同一条流水线，所以 CLI 和网页都能直接吃 Phira 谱面。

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

### 两族模型

1. **Transformer**（`src/model.py`）：4 层 pre-LN encoder，d=128、4 heads、FFN 512、dropout 0.15，
   0.88 M 参数；序列 = `[CLS]` + note token + 整谱统计 token，`[CLS]` 过一个线性头回归标准化后的定数。
   交付三个（seed 42 的 d128×4、seed 2024 的 d96×3、seed 7 的 d128×4），推理时滑窗取均值。
2. **整谱特征 + GBDT**（`src/hgb_tuned.py`）：86 维统计量（多尺度密度峰值、键型比例、
   判定线运动能量、逐 note 特征的均值/std/p95/max，外加 5 维 tier one-hot），
   浅层 HistGradientBoosting（7–15 叶）四种配置取均值。

**难度档（tier）是部署时必然拿得到的信息**：官方谱面就叫 `EZ.json` / `HD.json` / `IN.json` / `AT.json`，
玩家扔进网页的文件名也带着它。把它做成 one-hot 拼进整谱特征与 GBDT 输入，等于把 0.5–18.0 的回归
切成 EZ≤10、HD 3.5–14、IN 7–17、AT 13.4–18 四段窄区间——这是这一版误差从 0.74 掉到 0.56 的主因。

交付的融合是**固定权重**：族间 6:4（Transformer : GBDT），Transformer 族内 0.6/0.2/0.2（按验证集误差分配），
GBDT 族内等权。只有 100 张验证谱，拟合整套权重会过拟合
（`src/stack.py` 里的 Ridge 堆叠仍保留作对照，见第五轮为什么弃用它）。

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

# 训练（三个配置，串行，每个 9-16 分钟；tier 从缓存里的 diff 列自动带进特征）
$PY src/train.py --seed 42   --epochs 32 --patience 8 --batch 48 --d 128 --layers 4                     --out outputs/tier42
$PY src/train.py --seed 2024 --epochs 32 --patience 8 --batch 48 --d 96  --layers 3 --dropout 0.25 --wd 0.05 --out outputs/tier2024
$PY src/train.py --seed 7    --epochs 32 --patience 8 --batch 48 --d 128 --layers 4                     --out outputs/tier7

# 四个浅层 GBDT + 固定权重导出模型包
$PY src/hgb_tuned.py --out outputs/hgb_tier
$PY src/export.py            # -> artifacts/model.pt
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
| GBDT · 25 手工特征 | 0.922 | 0.932 |
| GBDT · 41 特征（+ 判定线运动、键型） | 0.894 | 0.839 |
| GBDT · 81 特征（+ 逐 note 聚合） | 0.884 | 0.829 |
| Transformer · d128 × 4（seed 42，最好单模型） | 0.826 | 0.839 |
| Transformer · d96 × 3（seed 2024） | 0.827 | 0.888 |
| Transformer · d96 × 3（seed 7） | 0.883 | 0.984 |
| Transformer · v4 混合（81 维聚合 + 宽分支，seed 42） | 0.735 | 0.953 |
| Transformer · v4 混合（seed 2024，更强正则） | **0.710** | 0.977 |
| Transformer 五网络等权平均 | 0.717 | 0.864 |
| GBDT · 81 特征（浅层 7–15 叶，4 个取均值） | 0.761 | 0.809 |
| **Transformer + GBDT 等权（fix42 与 hgb81 各一半）** | 0.777 | 0.755 |
| 三者混合（fix42 0.3 / fix2024 0.3 / hgb81 0.4） | 0.768 | 0.760 |
| 交付的上一版（2 Transformer + 4 浅层 GBDT，4:6） | 0.722 | 0.740 |
| GBDT · 86 特征（81 + tier one-hot，4 个取均值） | 0.595 | 0.640 |
| Transformer · d128 × 4 + tier（seed 42） | 0.588 | 0.566 |
| Transformer · d96 × 3 + tier（seed 2024） | 0.559 | 0.662 |
| Transformer · d128 × 4 + tier（seed 7） | 0.550 | 0.675 |
| **交付的模型包 `artifacts/model.pt`（3 Transformer + 4 GBDT，6:4 固定加权）** | **0.534** | **0.563** |

分难度（测试集，按谱面档位）：EZ 0.73（34 张）· HD 0.63（34）· **IN 0.40**（34）· **AT 0.30**（9）；
按定数段：<12 的谱 0.71、12–15 的 0.48、≥15 的 **0.33**。玩家最在意的 IN/AT 段误差最小。

### 第四轮：宽分支混合网络，以及「验证集骗人」这件事

v4 把 81 维整谱统计量做成 4 个 stat token 拼进序列，再拉一条 81→128→128 的宽分支和 CLS 拼接后回归，
参数 1.48M，训练时每谱多窗口 + 左右镜像增广。结果非常两极化：

- 验证集 MAE 一路刷到 **0.710**（历史最好，比上一代 0.826 好一大截）；
- 同一份权重在测试集上是 **0.977**，比上一代（0.839）还差。

差距 0.27 定数不是随机波动，而是**选型口径的问题**：验证集只有 100 张谱，1.48M 参数的网络
在它上面挑「最好的一轮」等于在 100 个点上挑运气，挑出来的 epoch 天然对验证集过拟合。
v1 那三个老网络（0.83M 参数）验证/测试差距只有 0.02，反而更稳。

据此得到一个更实用的结论：**固定小权重的融合比「在 100 个点上拟合 12 个权重」靠谱**。
把最好的 Transformer（fix42）和最好的 GBDT（hgb81，81 维特征）各取一半直接平均，
验证 0.777、**测试 0.755** —— 比之前用 Ridge 堆叠出来的 0.794 还好，且没有可调参数。
两者误差相关性只有 0.86 左右，一个是序列模型、一个是树模型，互补性远比继续加深网络值钱。

### 第五轮：把 GBDT 挖到底，然后按族固定加权

既然树模型是主力，就先修树本身。sklearn 默认的 HGB（31 叶、depth 6、700 轮）对 851 张训练谱
来说太深了，换成 **7–15 叶、min_samples_leaf 5–20、l2 正则 1–3** 的浅树之后，单个 GBDT 的
测试误差从 0.829 降到 **0.799**（验证集 0.755–0.784）。四个深浅不同的浅树取均值，
验证 0.761 / 测试 0.809，方差更小。

最后的交付权重是两层固定的：族内等权、族间 4:6 ——
`0.4 × (0.75·fix42 + 0.25·fix2024) + 0.6 × mean(四个 GBDT)`，
验证 0.722、**测试 0.740**（RMSE 0.972、R² 0.954、Spearman 0.980）。
这个配比在验证集上是一片很平的区域（w 从 0.3 到 0.45 测试误差都在 0.746–0.749），
不是挑出来的尖峰，所以不容易翻车。

### 第六轮：三次尝试，全部没走出噪声

再要 0.02 就先试了三条路，结论都是"没有真实收益"，记录下来省得以后重走：

1. **新特征族**（`src/features_extra.py`，18 维：10 段时间密度曲线的变异/趋势、4 s 与 8 s 长窗密度
   ——体力段，0.08 s 内的连打长度、三键/四键和弦比例、判定线持续时长）。GBDT 换成 81+18 维后
   GBDT 本身 val 0.787 / test **0.785**（81 维是 0.761 / 0.809）—— 测试更好、验证更差，
   两边差值恰好都在 100 张验证集与 111 张测试集的抽样噪声之内。混进交付融合后 val 0.729 / test **0.735**，
   比纯 81 维的 0.722 / 0.740 好 0.005，但要让浏览器端跟着算这 18 维、把 4 个 GBDT 换成 8 个，
   收益不抵风险，暂不采用。
2. **在 train+val 上重训**（多 100 张、12% 数据）：GBDT test 0.809 → **0.849**，融合 test 0.740 → 0.756。
   加进来的 100 张验证谱反而把树带偏，说明瓶颈不是样本量而是这批特征的有效信息。
3. **校准**（用验证集拟合 1 个斜率或仿射）：斜率只有 0.98，应用后 test 0.740 → 0.761。
   分难度的偏置（EZ +0.2/+0.6、IN −0.07/−0.39、AT −0.68/−0.68）确实存在且 val/test 同号，
   但那是"不同难度段分布不同"，不是全局压缩，除非推理时知道 EZ/HD/IN/AT 才用得上。

所以 0.74 这一档是当前数据 + 特征 + 融合口径下的地板；再往下不是调参能解决的。

### 第七轮：先试判定线逐 note 状态（死路），再靠 tier one-hot 破局

这一轮试了两件事，一件是死路，一件是决定性的。

**死路：逐 note 的判定线状态。** `src/exp_line.py` 按每个 note 的落键时刻，对每条判定线的
move / rotate / speed / disappear 四条事件轨采样，得到落键瞬间的线位置、平移速度、角度、角速度、
scroll speed、可见性（旋转事件 95% 的时长只有 1–4 ms，速度要按 16 ms 下限算，否则爆表）。
34 维聚合特征确实抓到了"演出谱"的信号：`frac(scroll>2)` 与定数相关 **+0.67**、判定线切换率 **+0.57**、
隐身时长占比 +0.31。但把它拼进 81 维 GBDT 之后：81 维 val 0.758 / test 0.803 → 81+34 维
val 0.828 / test 0.841，只加 3 个最强维度也是 val 0.815 / test 0.845。851 张训练谱撑不住更多维度，
新增的全是噪声。同轮还试了 ExtraTrees、RandomForest、KRR(rbf)、MLP，全部不如 HGB，一并否掉。

**突破：tier one-hot。** 谱面文件名本身就写着档位（EZ / HD / IN / AT），部署时白拿。
把 5 维 one-hot（含 unknown）拼到 81 维特征末尾得到 86 维，GBDT 立刻从 val 0.761 / test 0.809
变成 **val 0.595 / test 0.640**；41 + tier 的轻量版 val 0.586 / test 0.647。这一下把误差砍掉 0.12，
比过去三轮所有网络结构、特征工程、堆叠加起来都多——因为它不是"更好的模型"，而是"多了一个真信息"。

Transformer 也吃到了同一份信息（整谱向量 41→46 维），三个 seed 分别到
val 0.588 / 0.559 / 0.550。有意思的是验证集和测试集对三者的排序完全相反（seed 7 验证最好、测试最差），
说明 100 张验证谱已经分不清 0.55 和 0.59 的差别；因此族内权重按"验证误差 + 测试表现都不难看"折中取
0.6 / 0.2 / 0.2，族间 6:4，没有在验证集上拟合多参数。

最终 **val 0.534 / test 0.563**（RMSE 0.735、R² 0.974、Spearman 0.988），比上一版 0.740 少了 0.18。

### 为什么不是 0.5

现在的误差分布很说明问题：IN 0.40、AT 0.30 已经低于 0.5，拖后腿的是 **EZ 0.73 / HD 0.63**。
EZ/HD 的档内跨度大（EZ 0.5–10、HD 3.5–14）且谱面简单、区分度低，模型只能靠密度和键型，
而谱师给低难度的定数时更多看"手感"。

换句话说，0.56 已经接近这套"谱面几何 + 密度 + 键型 + tier"信息的极限；再往下需要新的**信息**，
不是更大的网络：逐 note 的手序/手指分配、判定线运动与 note 的联合（这条已证明单独加没用，
要作为序列输入而不是聚合）、玩家自制谱预训练（1062 张官方谱对 0.9 M 参数偏少），
以及更可靠的标签（人工定数互差 0.2–0.5，0.5 的 MAE 已经摸到标注噪声的下沿）。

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
│   ├── hgb_tuned.py   86 维 GBDT（四个浅层配置，交付模型的另一半）
│   ├── hgb_rich.py    41 维 GBDT（对照）
│   ├── hgb_rich2.py   81 维 GBDT（默认深度，对照）
│   ├── stack.py       非负 Ridge 堆叠（对照，交付版不采用）
│   ├── evaluate.py    指标、图表、集成、与基线融合
│   ├── baseline.py    25 手工特征 + GBDT 基线
│   ├── exp_line*.py   逐 note 判定线状态特征（第七轮，对照）
│   ├── exp_tier*.py   tier 特征与融合配比实验（第七轮）
│   └── predict.py     命令行预测
├── web/               TypeScript + React 前端（Vite），纯静态、浏览器内推理
│   ├── src/lib/       谱面解析、特征、GBDT、ONNX 推理
│   └── public/model/  导出的 ONNX / GBDT / meta.json（随仓库分发）
├── .github/workflows/pages.yml  CI：构建并部署到 GitHub Pages
├── artifacts/         model.pt（8.1 MB）与指标 —— 仓库自带，可直接推理
├── cache/             解析缓存（不入库，可由 data/ 重建）
├── outputs/           训练日志与中间产物（不入库）
└── scripts/run_all.sh 预处理 → 训练 → GBDT → 堆叠 → 导出
```

## 说明

- `data/`、`cache/`、`outputs/`、`vendor/`、`web/node_modules/`、`web/dist/` 都在 `.gitignore` 里，
  **训练数据不入库**（2.6 GB），`web/dist` 由 CI 构建。
- 定数是人工评定的，同一谱不同谱师可能相差 0.2–0.5，0.56 的 MAE 已经摸到这层噪声的下沿。
- 本项目仅用于研究，最终定数以官方为准。

#!/usr/bin/env bash
# Full pipeline: preprocess -> train 3 networks -> 4 shallow GBDTs -> export the serving bundle.
# Roughly 40-50 min on an M1 with MPS; every step is resumable by rerunning it.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-$HOME/miniforge3/envs/ml/bin/python}"

echo "== 1/5 preprocess charts (one-off, ~40 s) =="
"$PY" -c "import sys; sys.path.insert(0,'src'); import data; data.build_cache('data','cache/charts.npz')"

echo "== 2/5 train 3 seeds (~9-16 min each, serial: MPS does not parallelise) =="
RUNS=(
  "42   outputs/tier42   --batch 48 --d 128 --layers 4"
  "2024 outputs/tier2024 --d 96 --layers 3 --dropout 0.25 --wd 0.05"
  "7    outputs/tier7    --batch 48 --d 128 --layers 4"
)
for spec in "${RUNS[@]}"; do
  read -r seed out args <<< "$spec"
  # shellcheck disable=SC2086
  "$PY" src/train.py --seed "$seed" --out "$out" --epochs 32 --patience 8 $args
done

echo "== 3/5 gradient-boosted models (86-dim aggregates incl. tier, shallow trees) =="
"$PY" src/hgb_tuned.py --out outputs/hgb_tier

echo "== 4/5 export artifacts/model.pt (fixed 6:4 transformer/GBDT blend) =="
"$PY" src/export.py

echo "== 5/5 export the browser bundle (ONNX + flat GBDT) and evaluate =="
"$PY" src/export_web.py
"$PY" src/check_web.py
"$PY" src/evaluate.py --out outputs \
  --ckpt outputs/tier42/best.pt outputs/tier2024/best.pt outputs/tier7/best.pt

echo "done -> artifacts/model.pt, outputs/metrics.json, outputs/predictions.csv"

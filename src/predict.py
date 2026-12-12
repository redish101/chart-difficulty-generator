"""Predict the difficulty of a chart file.

Uses the packaged ensemble (artifacts/model.pt), so no checkpoint juggling is
needed:  python src/predict.py --chart path/to/IN.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import data as D  # noqa: E402
from predictor import Predictor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict a Phigros chart difficulty")
    ap.add_argument("--chart", required=True, help="chart JSON with judgeLineList")
    ap.add_argument("--device", default="cpu", help="cpu or mps")
    ap.add_argument("--json", action="store_true", help="print the raw result as JSON")
    ap.add_argument(
        "--tier",
        default="auto",
        choices=["auto", "EZ", "HD", "IN", "AT", "unknown"],
        help="difficulty tier; auto reads it from the file name",
    )
    args = ap.parse_args()

    with open(args.chart, encoding="utf-8") as f:
        chart = json.load(f)
    tier = args.tier
    if tier == "auto":
        stem = os.path.splitext(os.path.basename(args.chart))[0]
        tier = stem.upper() if D.tier_index(stem.upper()) >= 0 else "unknown"
    result = Predictor(device=args.device).predict(chart, tier=tier)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"{result['difficulty']:.2f}  ({os.path.basename(args.chart)}, tier {result['tier']})")
    print(
        f"notes {result['notes']} · {result['duration']:.1f} s · "
        f"{result['bpm']:.0f} BPM · {result['nps']:.1f} nps · "
        f"{result['windows']} windows · model spread {result['spread']:.2f}"
    )
    for name, values in result["models"].items():
        detail = ", ".join(f"{k} {v:.2f}" for k, v in values.items())
        print(f"  {name:8s} {detail}")


if __name__ == "__main__":
    main()

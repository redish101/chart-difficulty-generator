"""End-to-end inference: one chart JSON object -> predicted difficulty.

Loads artifacts/model.pt, a self-contained bundle with the three transformer
checkpoints, the two gradient-boosted models and the ridge stack weights.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import data as D  # noqa: E402
import inference as INF  # noqa: E402

ROOT = os.path.dirname(_HERE)
DEFAULT_BUNDLE = os.path.join(ROOT, "artifacts", "model.pt")


def chart_cache(notes: np.ndarray, meta: np.ndarray, tier: int = -1) -> dict:
    """Minimal single-chart cache, so the training-time windowing code can be reused."""
    return {
        "notes": notes,
        "offsets": np.array([0, len(notes)], dtype=np.int64),
        "meta": meta[None, :].astype(np.float32),
        "y": np.zeros(1, dtype=np.float32),
        "diff": np.array([D.tier_index(tier)]),
    }


def _n_windows(length: int, window: int, stride: int) -> int:
    """Same sliding-window count as ChartWindows (the last window is pinned to the tail)."""
    if length <= window:
        return 1
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return len(starts)


class Predictor:
    def __init__(self, bundle_path: str = DEFAULT_BUNDLE, device: str = "cpu"):
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"{bundle_path} not found; run `python src/export.py` to build it"
            )
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.bundle = bundle
        self.device = torch.device(device)
        self.window = int(bundle.get("window", 512))
        self.stride = int(bundle.get("stride", 256))
        self.nets = [(e, e["net"].to(self.device).eval()) for e in bundle["nets"]]

    @torch.no_grad()
    def predict(self, chart: dict, detail: bool = True, tier=None) -> dict:
        notes, meta = D.parse_chart_obj(chart)
        if len(notes) < 8:
            raise ValueError("chart has fewer than 8 notes")
        cache = chart_cache(notes, meta, tier)
        idx = np.array([0])
        feats, per_model = [], {}
        for entry, net in self.nets:
            out = INF.predict_charts(
                net, cache, idx, (entry["glob_mean"], entry["glob_std"]),
                window=self.window, stride=self.stride, device=str(self.device), batch_size=16,
            )
            mean = float(out["mean"][0] * entry["y_std"] + entry["y_mean"])
            hardest = float(out["max"][0] * entry["y_std"] + entry["y_mean"])
            feats += [mean, hardest]
            per_model[entry["tag"]] = {"window_mean": round(mean, 3),
                                       "hardest_window": round(hardest, 3)}
        for hgb in self.bundle["hgbs"]:
            x = (D.chart_global(notes, meta, tier) if hgb["kind"] == "glob41"
                 else D.chart_aggregate(notes, meta, tier))
            value = float(hgb["model"].predict(x[None, :])[0])
            feats.append(value)
            per_model[hgb["tag"]] = {"prediction": round(value, 3)}
        pred = float(np.dot(feats, self.bundle["weights"]) + self.bundle["intercept"])

        net_means = [v["window_mean"] for v in per_model.values() if "window_mean" in v]
        duration = float(meta[3])
        result = {
            "difficulty": round(pred, 2),
            "spread": round(float(np.std(net_means)), 3) if net_means else 0.0,
            "notes": int(len(notes)),
            "duration": round(duration, 1),
            "bpm": float(meta[0]),
            "nps": round(len(notes) / duration, 1) if duration > 0 else 0.0,
            "windows": _n_windows(len(notes), self.window, self.stride),
            "tier": "unknown" if D.tier_index(tier) < 0 else D.TIERS[D.tier_index(tier)],
        }
        if detail:
            result["models"] = per_model
        return result

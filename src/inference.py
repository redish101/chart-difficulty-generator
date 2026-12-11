"""Sliding-window inference shared by training-time validation and evaluation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

import dataset as DS


@torch.no_grad()
def predict_charts(
    model: torch.nn.Module,
    cache: dict,
    indices: np.ndarray,
    glob_stats,
    window: int = 512,
    stride: int = 256,
    device: str = "cpu",
    batch_size: int = 32,
    agg_stats=None,
) -> dict:
    """Return per-chart mean/max predictions in difficulty units."""
    model.eval()
    ds = DS.ChartWindows(
        cache,
        indices,
        window=window,
        train=False,
        stride=stride,
        glob_stats=glob_stats,
        agg_stats=agg_stats,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=DS.collate)
    pos = {int(c): i for i, c in enumerate(np.asarray(indices))}
    sums = np.zeros(len(pos), dtype=np.float64)
    maxs = np.full(len(pos), -1e9, dtype=np.float64)
    counts = np.zeros(len(pos), dtype=np.int64)
    for b in loader:
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        if getattr(model, "n_agg", 0):
            pred = model(b["type"], b["cont"], b["line"], b["side"], b["glob"], b["mask"], agg=b["agg"])
        else:
            pred = model(b["type"], b["cont"], b["line"], b["side"], b["glob"], b["mask"])
        pred = pred.float().cpu().numpy()
        for chart, p in zip(b["chart"].tolist(), pred.tolist()):
            j = pos[chart]
            sums[j] += p
            maxs[j] = max(maxs[j], p)
            counts[j] += 1
    counts = np.maximum(counts, 1)
    return {
        "mean": sums / counts,
        "max": maxs,
        "count": counts,
    }

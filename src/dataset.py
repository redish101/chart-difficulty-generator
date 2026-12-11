"""Dataset / collate for chart windows."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

import data as D


class ChartWindows(Dataset):
    """Training: one random window per chart per epoch. Eval: all sliding windows."""

    def __init__(
        self,
        cache: dict,
        indices: np.ndarray,
        window: int = 512,
        train: bool = True,
        stride: int = 256,
        seed: int = 0,
        glob_stats: tuple[np.ndarray, np.ndarray] | None = None,
        for_eval: bool = False,
    ):
        self.cache = cache
        self.window = window
        self.train = train
        self.indices = np.asarray(indices)
        self.y = cache["y"].astype(np.float32)
        self.rng = np.random.default_rng(seed)
        self.stride = stride

        notes = cache["notes"]
        offsets = cache["offsets"]
        # Precompute per-chart features once (charts are small: 684k notes total).
        self.cont = []
        self.glob = []
        for c in range(len(self.y)):
            n = notes[offsets[c] : offsets[c + 1]]
            dur = float(cache["meta"][c, 3])
            self.cont.append(D.chart_cont(n, dur))
            self.glob.append(D.chart_global(n, cache["meta"][c]))
        self.glob = np.stack(self.glob)

        if glob_stats is None:
            g = self.glob[self.indices]
            self.glob_mean = g.mean(0)
            self.glob_std = g.std(0) + 1e-6
        else:
            self.glob_mean, self.glob_std = glob_stats
            # Old checkpoints were trained on fewer columns; keep only those.
            self.glob = self.glob[:, : len(np.atleast_1d(self.glob_mean))]
        self.glob_z = (self.glob - self.glob_mean) / self.glob_std

        if train:
            self.samples = [(int(c), -1) for c in self.indices]
        else:
            samples = []
            for c in self.indices:
                L = len(self.cont[c])
                for s in D.window_starts(L, window, stride, False):
                    samples.append((int(c), int(s)))
            self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, k: int):
        c, start = self.samples[k]
        if start < 0:
            L = len(self.cont[c])
            start = D.window_starts(L, self.window, self.stride, True, self.rng)[0]
        notes = self.cache["notes"][self.cache["offsets"][c] : self.cache["offsets"][c + 1]]
        w = self.window
        sl = slice(start, start + w)
        sub = notes[sl]
        n = len(sub)
        return {
            "type": torch.from_numpy(sub[:, 1].astype(np.int64)),
            "cont": torch.from_numpy(self.cont[c][sl].copy()),
            "line": torch.from_numpy(np.clip(sub[:, 6], 0, D.N_LINES - 1).astype(np.int64)),
            "side": torch.from_numpy(np.clip(sub[:, 7], 0, 1).astype(np.int64)),
            "glob": torch.from_numpy(self.glob_z[c].copy()),
            "y": torch.tensor(float(self.y[c])),
            "chart": torch.tensor(c),
            "start": torch.tensor(start),
            "length": torch.tensor(n),
        }


def collate(batch: list[dict]) -> dict:
    b = len(batch)
    T = max(x["length"].item() for x in batch)
    out = {
        "type": torch.zeros(b, T, dtype=torch.long),
        "cont": torch.zeros(b, T, D.N_CONT),
        "line": torch.zeros(b, T, dtype=torch.long),
        "side": torch.zeros(b, T, dtype=torch.long),
        "mask": torch.zeros(b, T, dtype=torch.bool),
        "glob": torch.stack([x["glob"] for x in batch]),
        "y": torch.stack([x["y"] for x in batch]),
        "chart": torch.stack([x["chart"] for x in batch]),
        "start": torch.tensor([x["start"].item() for x in batch]),
    }
    for i, x in enumerate(batch):
        n = x["length"].item()
        out["type"][i, :n] = x["type"]
        out["cont"][i, :n] = x["cont"]
        out["line"][i, :n] = x["line"]
        out["side"][i, :n] = x["side"]
        out["mask"][i, :n] = True
    return out

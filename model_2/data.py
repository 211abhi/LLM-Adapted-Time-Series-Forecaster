"""Standard ETT benchmark protocol (Informer / Autoformer / PatchTST / GPT4TS splits).

- 12 / 4 / 4 months train / val / test (ETTh: hourly, ETTm: 15-min -> x4 rows)
- StandardScaler fit on the TRAIN split only, applied to all splits
- "M" setting: all 7 channels, channel-independent (each channel is a separate univariate sample)
- metrics reported on the scaled data (as in the literature)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def borders(name: str, seq_len: int):
    unit = 24 * 4 if name.startswith("ETTm") else 24          # rows per day
    m = 30 * unit                                              # rows per "month"
    b1 = [0, 12 * m - seq_len, 16 * m - seq_len]
    b2 = [12 * m, 16 * m, 20 * m]
    return b1, b2


class ETTSplit:
    """One split of one ETT dataset, held on the GPU as a (C, T) tensor.

    Batches are gathered with advanced indexing (no DataLoader workers needed).
    A sample is (window start w, channel c) -> x = series[c, w:w+L], y = series[c, w+L:w+L+H].
    """

    def __init__(self, name: str, split: str, seq_len: int, pred_len: int, device: str,
                 channels: str = "M") -> None:
        df = pd.read_csv(RAW_DIR / f"{name}.csv")
        data = df.drop(columns=["date"]).values.astype(np.float32)
        if channels == "S":
            data = data[:, -1:]                                # OT only
        b1, b2 = borders(name, seq_len)
        train = data[b1[0]:b2[0]]
        self.mean, self.std = train.mean(0), train.std(0)
        i = {"train": 0, "val": 1, "test": 2}[split]
        seg = (data[b1[i]:b2[i]] - self.mean) / self.std
        self.series = torch.tensor(seg.T.copy(), device=device)   # (C, T)
        self.L, self.H = seq_len, pred_len
        self.C, T = self.series.shape
        self.n_windows = T - seq_len - pred_len + 1
        self.device = device
        self._offs = torch.arange(seq_len + pred_len, device=device)

    def __len__(self) -> int:
        return self.n_windows * self.C

    def gather(self, flat_idx: torch.Tensor):
        w, c = flat_idx // self.C, flat_idx % self.C
        seg = self.series[c[:, None], w[:, None] + self._offs]     # (B, L+H)
        return seg[:, :self.L], seg[:, self.L:]

    def batches(self, batch_size: int, shuffle: bool, max_samples: int | None = None, generator=None):
        n = len(self)
        idx = torch.randperm(n, device=self.device, generator=generator) if shuffle else \
            torch.arange(n, device=self.device)
        if max_samples is not None and max_samples < n:
            idx = idx[:max_samples]
        for s in range(0, len(idx), batch_size):
            yield self.gather(idx[s:s + batch_size])

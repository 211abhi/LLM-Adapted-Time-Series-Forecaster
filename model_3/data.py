"""Multi-domain benchmark data (standard long-term-forecasting protocol, as in Autoformer / PatchTST / GPT4TS).

Domains (field):
    ETTh1, ETTh2, ETTm1, ETTm2  electricity transformers (1 h / 15 min, 7 ch)  split 12/4/4 months
    Weather                     meteorology (10 min, 21 ch)                    split 70/10/20 %
    Electricity                 power demand of 321 clients (1 h)              split 70/10/20 %
    Exchange                    finance, daily FX rates of 8 countries          split 70/10/20 %

All channels used, channel-independent; z-score fit on each dataset's TRAIN split; metrics on scaled data.
Files come from thuml's official mirror: huggingface.co/datasets/thuml/Time-Series-Library
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DOMAINS = {  # name: (file, field)
    "ETTh1": ("ETTh1.csv", "energy (transformer)"),
    "ETTh2": ("ETTh2.csv", "energy (transformer)"),
    "ETTm1": ("ETTm1.csv", "energy (transformer)"),
    "ETTm2": ("ETTm2.csv", "energy (transformer)"),
    "Weather": ("weather.csv", "meteorology"),
    "Electricity": ("electricity.csv", "energy demand"),
    "Exchange": ("exchange_rate.csv", "finance"),
}
ALL = list(DOMAINS)


def borders(name: str, n_rows: int, seq_len: int):
    if name.startswith("ETT"):
        m = 30 * (96 if name.startswith("ETTm") else 24)
        return [0, 12 * m - seq_len, 16 * m - seq_len], [12 * m, 16 * m, 20 * m]
    n_tr, n_te = int(n_rows * 0.7), int(n_rows * 0.2)
    n_va = n_rows - n_tr - n_te
    return [0, n_tr - seq_len, n_rows - n_te - seq_len], [n_tr, n_tr + n_va, n_rows]


class Split:
    """One split of one dataset on the GPU as (C, T). Sample = (window w, channel c)."""

    def __init__(self, name: str, split: str, seq_len: int, pred_len: int, device: str = "cuda") -> None:
        df = pd.read_csv(RAW_DIR / DOMAINS[name][0])
        data = df.drop(columns=["date"]).values.astype(np.float32)
        b1, b2 = borders(name, len(data), seq_len)
        tr = data[b1[0]:b2[0]]
        mean, std = tr.mean(0), tr.std(0)
        std[std == 0] = 1.0
        i = {"train": 0, "val": 1, "test": 2}[split]
        self.series = torch.tensor(((data[b1[i]:b2[i]] - mean) / std).T.copy(), device=device)
        self.name, self.L, self.H, self.device = name, seq_len, pred_len, device
        self.C, T = self.series.shape
        self.n_windows = T - seq_len - pred_len + 1
        self._offs = torch.arange(seq_len + pred_len, device=device)

    def __len__(self) -> int:
        return self.n_windows * self.C

    def gather(self, idx: torch.Tensor):
        w, c = idx // self.C, idx % self.C
        seg = self.series[c[:, None], w[:, None] + self._offs]
        return seg[:, :self.L], seg[:, self.L:]

    def indices(self, n: int | None = None, seed: int | None = None, generator=None):
        """All indices in order (n=None), or n random ones (fixed if seed given)."""
        N = len(self)
        if n is None or n >= N:
            return torch.arange(N, device=self.device) if generator is None else \
                torch.randperm(N, device=self.device, generator=generator)
        if seed is not None:
            g = torch.Generator(device=self.device); g.manual_seed(seed)
            return torch.randperm(N, device=self.device, generator=g)[:n].sort().values
        return torch.randint(0, N, (n,), device=self.device, generator=generator)

    def strided(self, stride: int):
        """All channels of every `stride`-th window start (stride 1 = the full standard test set)."""
        w = torch.arange(0, self.n_windows, stride, device=self.device)
        return (w[:, None] * self.C + torch.arange(self.C, device=self.device)).flatten()

    def batches(self, idx: torch.Tensor, batch_size: int):
        for s in range(0, len(idx), batch_size):
            yield self.gather(idx[s:s + batch_size])

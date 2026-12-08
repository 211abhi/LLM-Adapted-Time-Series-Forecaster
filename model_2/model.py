"""Model 2: patch tokens + learned soft prompt -> frozen GPT-2 -> flatten head (with RevIN).

    x (B, L) --RevIN--> patches (B, N, P) --Linear--> tokens (B, N, d)
    [soft prompt (T, d) || tokens]  --> backbone -->  outputs at the N patch positions
    flatten (N*d) --Linear--> (B, H) --RevIN^-1--> forecast

Backbones (for ablations), all sharing everything else:
    gpt2         pretrained GPT-2, every weight frozen (gradients flow through it)
    gpt2_ln      pretrained GPT-2, only LayerNorms + position embeddings trainable (GPT4TS-style)
    gpt2_random  randomly initialised GPT-2, frozen        -> does PRETRAINING matter?
    attn         one trainable Transformer layer            -> does a big LLM beat a tiny model?
    none         no backbone, tokens go straight to head    -> does the LLM help at all?
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model

CACHE = str(__import__("pathlib").Path(__file__).resolve().parent.parent / ".cache" / "llm")


class RevIN(nn.Module):
    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def norm(self, x):
        self.mu = x.mean(1, keepdim=True).detach()
        self.sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + self.eps).detach()
        return (x - self.mu) / self.sd

    def denorm(self, y):
        return y * self.sd + self.mu


def build_backbone(kind: str, n_layers: int):
    if kind == "none":
        return None, 768
    if kind == "attn":
        layer = nn.TransformerEncoderLayer(768, 12, 3072, dropout=0.1, batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, 1, enable_nested_tensor=False), 768
    if kind == "gpt2_random":
        m = GPT2Model(GPT2Config(n_layer=n_layers))
    else:
        m = GPT2Model.from_pretrained("gpt2", cache_dir=CACHE)
        m.h = m.h[:n_layers]
        m.config.n_layer = n_layers
    for name, p in m.named_parameters():
        p.requires_grad = kind == "gpt2_ln" and ("ln" in name or "wpe" in name)
    return m, m.config.n_embd


class Model2(nn.Module):
    def __init__(self, seq_len=336, pred_len=96, patch_len=16, stride=8, backbone="gpt2",
                 n_layers=6, prompt_len=16, dropout=0.1) -> None:
        super().__init__()
        self.kind = backbone
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (seq_len - patch_len) // stride + 2          # +1 from end padding (PatchTST)
        self.revin = RevIN()
        self.backbone, d = build_backbone(backbone, n_layers)
        self.embed = nn.Linear(patch_len, d)
        self.prompt_len = prompt_len if backbone.startswith("gpt2") else 0
        if self.prompt_len:
            # init soft prompt from random real-token embeddings (standard prompt-tuning init)
            wte = self.backbone.wte.weight.detach()
            idx = torch.randint(0, wte.size(0), (prompt_len,), generator=torch.Generator().manual_seed(0))
            self.prompt = nn.Parameter(wte[idx].clone())
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.n_patches * d, pred_len)

    def forward(self, x):                                   # x: (B, L)
        x = self.revin.norm(x)
        x = F.pad(x.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        p = x.unfold(1, self.patch_len, self.stride)        # (B, N, P)
        tok = self.embed(p)                                 # (B, N, d)
        if self.kind == "none":
            h = tok
        elif self.kind == "attn":
            h = self.backbone(tok)
        else:
            if self.prompt_len:
                tok = torch.cat([self.prompt.unsqueeze(0).expand(tok.size(0), -1, -1), tok], 1)
            h = self.backbone(inputs_embeds=tok).last_hidden_state[:, self.prompt_len:]
        y = self.head(self.drop(h.flatten(1)))
        return self.revin.denorm(y)


class DLinear(nn.Module):
    """DLinear (Zeng et al., AAAI 2023), shared across channels: moving-average decomposition + 2 linears."""

    def __init__(self, seq_len=336, pred_len=96, kernel=25) -> None:
        super().__init__()
        self.k = kernel
        self.seasonal = nn.Linear(seq_len, pred_len)
        self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        pad = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, pad), x, x[:, -1:].repeat(1, pad)], 1)
        trend = F.avg_pool1d(xp.unsqueeze(1), self.k, stride=1).squeeze(1)
        return self.seasonal(x - trend) + self.trend(trend)


def count_params(m: nn.Module):
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable

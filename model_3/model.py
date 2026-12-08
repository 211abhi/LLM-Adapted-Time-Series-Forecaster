"""Model 3: shared encoder + per-domain soft prompts + frozen LLM + shared output head.

    x (B, L) --RevIN--> patches (16, stride 8 -> N=42) --encoder (Linear)--> N tokens
    [ prompt[domain] (T x d)  ||  N tokens ]  --> frozen LLM -->  outputs at the N patch positions
    flatten --head[domain] (Linear)--> (B, H) --RevIN^-1--> forecast

`n_prompts` / `n_heads` give one row per domain; a model with n_prompts=1 uses one shared prompt.
The LLM is any HF decoder that accepts `inputs_embeds` (GPT-2 family, Qwen2.5, Llama, ...), always frozen.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE = str(Path(__file__).resolve().parent.parent / ".cache" / "llm")


class RevIN(nn.Module):
    def norm(self, x):
        self.mu = x.mean(1, keepdim=True).detach()
        self.sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5).detach()
        return (x - self.mu) / self.sd

    def denorm(self, y):
        return y * self.sd + self.mu


def load_llm(name: str, n_layers: int | None, random_init: bool = False, bf16: bool = False):
    """Frozen HF decoder, optionally truncated to its first n_layers blocks. Returns (model, hidden size)."""
    from transformers import AutoConfig, AutoModel
    if random_init:
        cfg = AutoConfig.from_pretrained(name, cache_dir=CACHE)
        m = AutoModel.from_config(cfg)
        if bf16: m = m.to(torch.bfloat16)
    else:
        m = AutoModel.from_pretrained(name, cache_dir=CACHE, dtype=torch.bfloat16 if bf16 else torch.float32)
    if n_layers:
        blocks_attr = "h" if hasattr(m, "h") else "layers"
        setattr(m, blocks_attr, getattr(m, blocks_attr)[:n_layers])
        for k in ("n_layer", "num_hidden_layers"):
            if hasattr(m.config, k): setattr(m.config, k, n_layers)
        if hasattr(m.config, "layer_types") and m.config.layer_types:
            m.config.layer_types = m.config.layer_types[:n_layers]
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    return m, m.config.hidden_size


class Forecaster(nn.Module):
    def __init__(self, llm: str | None = "gpt2", n_layers: int | None = 6, seq_len=336, pred_len=96,
                 patch_len=16, stride=8, prompt_len=16, n_prompts=1, n_heads=1, dropout=0.1,
                 random_init=False, llm_dropout=False, llm_bf16=False, grad_ckpt=False,
                 match_scale=False) -> None:
        super().__init__()
        self.llm_dropout, self.grad_ckpt = llm_dropout, grad_ckpt
        self.patch_len, self.stride, self.prompt_len = patch_len, stride, prompt_len if llm else 0
        self.n_patches = (seq_len - patch_len) // stride + 2
        self.revin = RevIN()
        if llm:
            self.llm, d = load_llm(llm, n_layers, random_init, llm_bf16)
            if grad_ckpt:   # recompute activations in backward (memory for big LLMs); needs train mode,
                self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if not llm_dropout:   # so dropout is disabled by p=0 instead of eval()
                    for mod in self.llm.modules():
                        if isinstance(mod, nn.Dropout): mod.p = 0.0
            wte = self.llm.get_input_embeddings().weight.detach().float()
            g = torch.Generator().manual_seed(0)
            init = wte[torch.randint(0, wte.size(0), (prompt_len,), generator=g)].clone()
            self.prompts = nn.Parameter(init.unsqueeze(0).repeat(n_prompts, 1, 1))   # (K, T, d)
        else:
            self.llm, d = None, 768
        self.d = d
        self.encoder = nn.Linear(patch_len, d)
        # match_scale: start the patch tokens at the LLM's own embedding scale, and LayerNorm the LLM output
        # before the head, so LLMs with very different activation scales are compared on equal footing
        self.out_norm = nn.LayerNorm(d) if match_scale else nn.Identity()
        if match_scale and llm:
            with torch.no_grad():
                x = torch.randn(4096, patch_len)
                s = wte.std().item() / self.encoder(x).std().item()
                self.encoder.weight.mul_(s); self.encoder.bias.mul_(s)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleList(nn.Linear(self.n_patches * d, pred_len) for _ in range(n_heads))

    # --- surgery used by stage C: copy the shared prompt / head into one slot per domain
    def expand(self, n_prompts: int | None = None, n_heads: int | None = None):
        if n_prompts and self.llm is not None and self.prompts.size(0) != n_prompts:
            self.prompts = nn.Parameter(self.prompts.data[:1].repeat(n_prompts, 1, 1).clone())
        if n_heads and len(self.heads) != n_heads:
            src = self.heads[0]
            new = nn.ModuleList(nn.Linear(src.in_features, src.out_features) for _ in range(n_heads))
            for h in new: h.load_state_dict(src.state_dict())
            self.heads = new.to(src.weight.device)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.llm is not None and not self.llm_dropout and not (self.grad_ckpt and mode):
            self.llm.eval()                             # frozen LLM, its dropout off (default)
        return self

    def forward(self, x, dom: int = 0):
        x = self.revin.norm(x)
        x = F.pad(x.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        tok = self.encoder(x.unfold(1, self.patch_len, self.stride))               # (B, N, d)
        if self.llm is not None:
            p = self.prompts[dom if self.prompts.size(0) > 1 else 0]
            tok = torch.cat([p.unsqueeze(0).expand(tok.size(0), -1, -1).to(tok.dtype), tok], 1)
            tok = self.llm(inputs_embeds=tok).last_hidden_state[:, self.prompt_len:]
        head = self.heads[dom if len(self.heads) > 1 else 0]
        return self.revin.denorm(head(self.drop(self.out_norm(tok).flatten(1))))


class DLinear(nn.Module):
    def __init__(self, seq_len=336, pred_len=96, kernel=25) -> None:
        super().__init__()
        self.k = kernel
        self.seasonal, self.trend = nn.Linear(seq_len, pred_len), nn.Linear(seq_len, pred_len)

    def forward(self, x, dom: int = 0):
        pad = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, pad), x, x[:, -1:].repeat(1, pad)], 1)
        trend = F.avg_pool1d(xp.unsqueeze(1), self.k, stride=1).squeeze(1)
        return self.seasonal(x - trend) + self.trend(trend)


def n_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

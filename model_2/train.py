"""Train + test one (dataset, horizon, variant). Results -> model_2/runs/<dataset>_H<H>/<variant>/metrics.json

Usage: python model_2/train.py --data ETTh1 --pred_len 96 --variant gpt2
variants: gpt2 | gpt2_ln | gpt2_random | attn | none | dlinear | persistence
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ETTSplit
from model import Model2, DLinear, count_params

ROOT = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--data", default="ETTh1")
p.add_argument("--pred_len", type=int, default=96)
p.add_argument("--seq_len", type=int, default=336)
p.add_argument("--variant", default="gpt2")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--patience", type=int, default=3)
p.add_argument("--batch", type=int, default=64)     # 64 = same throughput as 128 on a 6 GB laptop GPU, half the VRAM
p.add_argument("--lr", type=float, default=None)
p.add_argument("--epoch_samples", type=int, default=None, help="cap samples per epoch (big ETTm sets)")
p.add_argument("--seed", type=int, default=2021)
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
out = ROOT / "runs" / f"{a.data}_H{a.pred_len}" / a.variant
out.mkdir(parents=True, exist_ok=True)

tr, va, te = (ETTSplit(a.data, s, a.seq_len, a.pred_len, dev) for s in ("train", "val", "test"))
print(f"[{a.data} H={a.pred_len} {a.variant}] samples train={len(tr)} val={len(va)} test={len(te)}", flush=True)


@torch.no_grad()
def evaluate(model, split, keep_per_step=False):
    if model is not None: model.eval()
    se = ae = 0.0; n = 0; step_se = torch.zeros(a.pred_len, device=dev); step_ae = step_se.clone()
    for x, y in split.batches(512, shuffle=False):
        if model is None:
            pred = x[:, -1:].expand_as(y)                       # persistence
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            pred = pred.float()
        d = pred - y
        se += (d ** 2).sum().item(); ae += d.abs().sum().item(); n += d.numel()
        if keep_per_step:
            step_se += (d ** 2).sum(0); step_ae += d.abs().sum(0)
    res = {"mse": se / n, "mae": ae / n}
    if keep_per_step:
        rows = n / a.pred_len
        res["mse_per_step"] = (step_se / rows).tolist(); res["mae_per_step"] = (step_ae / rows).tolist()
    return res


t_start = time.time()
if a.variant == "persistence":
    model, params, epochs_run = None, (0, 0), 0
else:
    if a.variant == "dlinear":
        model = DLinear(a.seq_len, a.pred_len).to(dev); lr = a.lr or 5e-3
    else:
        model = Model2(a.seq_len, a.pred_len, backbone=a.variant).to(dev); lr = a.lr or 1e-4
    params = count_params(model)
    print(f"params total={params[0] / 1e6:.2f}M trainable={params[1] / 1e6:.3f}M lr={lr}", flush=True)
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr)
    steps_per_epoch = math.ceil(min(len(tr), a.epoch_samples or len(tr)) / a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps_per_epoch, eta_min=lr * 0.01)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    best, best_state, bad, epochs_run = float("inf"), None, 0, 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0
        for x, y in tr.batches(a.batch, shuffle=True, max_samples=a.epoch_samples, generator=gen):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.mse_loss(model(x).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        v = evaluate(model, va)["mse"]; epochs_run = ep
        tag = ""
        if v < best:
            best, bad, tag = v, 0, " *"
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        print(f"  epoch {ep:2d} train_mse={tot / nb:.4f} val_mse={v:.4f} {time.time() - t0:.0f}s "
              f"vram={torch.cuda.max_memory_allocated() / 2**30:.1f}G{tag}", flush=True)
        if bad >= a.patience:
            print(f"  early stop at epoch {ep}", flush=True); break
    model.load_state_dict(best_state)
    if a.variant in ("gpt2", "gpt2_ln", "dlinear"):
        torch.save({k: v for k, v in best_state.items()}, out / "best.pt")

val = evaluate(model, va)
test = evaluate(model, te, keep_per_step=True)
res = {"data": a.data, "pred_len": a.pred_len, "seq_len": a.seq_len, "variant": a.variant,
       "val_mse": val["mse"], "val_mae": val["mae"], "test_mse": test["mse"], "test_mae": test["mae"],
       "mse_per_step": test["mse_per_step"], "mae_per_step": test["mae_per_step"],
       "params_total": params[0], "params_trainable": params[1], "epochs": epochs_run,
       "minutes": (time.time() - t_start) / 60, "seed": a.seed}
json.dump(res, open(out / "metrics.json", "w"), indent=2)
print(f"RESULT {a.data} H={a.pred_len} {a.variant:12s} test MSE={test['mse']:.4f} MAE={test['mae']:.4f} "
      f"(val MSE={val['mse']:.4f}) | {res['minutes']:.1f} min", flush=True)

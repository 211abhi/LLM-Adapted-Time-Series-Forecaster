"""Run one experiment of the Model 3 study and record it.

Stages
  A  separate    one model per domain: own encoder + own prompt + own head, frozen LLM     (--domain X)
  B  shared      one encoder + one prompt + one head trained on all domains, frozen LLM
  C  specialise  start from a B run, freeze encoder/head/LLM; train per-domain parts:
                   --mode prompt  -> one new soft prompt per domain   (16 x d  = 12k params for GPT-2)
                   --mode head    -> one new output head per domain   (control: classic fine-tuning)
                   --mode both    -> one new prompt AND one new head per domain (prompt lr 1e-3, head lr 1e-4)
  Baselines (stage A): --variant persistence | dlinear | none (encoder+head, no LLM)

Every run writes model_3/runs/<run_id>/{config.json, log.jsonl, metrics.json, weights.pt}
and appends one row to model_3/runs/ledger.jsonl (the experiment record).

  python model_3/train.py --stage A --domain Weather
  python model_3/train.py --stage B
  python model_3/train.py --stage C --mode prompt --init B_gpt2
"""
from __future__ import annotations

import argparse, hashlib, json, math, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import ALL, DOMAINS, Split
from model import DLinear, Forecaster, n_trainable

p = argparse.ArgumentParser()
p.add_argument("--stage", required=True, choices=["A", "B", "C"])
p.add_argument("--variant", default="llm", choices=["llm", "none", "dlinear", "persistence"])
p.add_argument("--mode", default="prompt", choices=["prompt", "head", "both"], help="stage C only")
p.add_argument("--larger_llm", action="store_true", help="stage C only: keep --n_layers instead of inheriting it from the B run (same hidden size required)")
p.add_argument("--domain", help="stage A only")
p.add_argument("--domains", default=",".join(ALL))
p.add_argument("--init", help="stage C: run_id of the B run to start from")
p.add_argument("--llm", default="gpt2")
p.add_argument("--n_layers", type=int, default=6, help="0 = all layers")
p.add_argument("--random_init", action="store_true", help="control: randomly initialised LLM")
p.add_argument("--llm_dropout", action="store_true", help="keep the frozen LLM's dropout on in training (as GPT4TS/Model 2)")
p.add_argument("--llm_bf16", action="store_true", help="store frozen LLM weights in bf16 (memory)")
p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing in the LLM (memory)")
p.add_argument("--match_scale", action="store_true", help="token/output scale matching (LLM-scaling study)")
p.add_argument("--prompt_len", type=int, default=16)
p.add_argument("--seq_len", type=int, default=336)
p.add_argument("--pred_len", type=int, default=96)
p.add_argument("--epochs", type=int)
p.add_argument("--patience", type=int)
p.add_argument("--samples", type=int, help="training samples per domain per epoch")
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float)
p.add_argument("--eval_batch", type=int, default=1024)
p.add_argument("--val_samples", type=int, default=10000, help="fixed val subset per domain (model selection)")
p.add_argument("--test_stride", default="Electricity:4",
               help="window-start stride per domain for the test set, e.g. 'Electricity:4' (others: full)")
p.add_argument("--full_test_too", action="store_true", help="also report the full (stride 1) test score")
p.add_argument("--seed", type=int, default=2021)
p.add_argument("--run_id")
p.add_argument("--tag", default="", help="suffix appended to the run_id (protocol variants)")
p.add_argument("--note", default="")
a = p.parse_args()

# ---- defaults per stage
D = {"A": dict(epochs=6, patience=2, samples=60000, lr=1e-4),
     "B": dict(epochs=8, patience=2, samples=30000, lr=1e-4),
     "C": dict(epochs=5, patience=2, samples=20000, lr=1e-3 if a.mode == "prompt" else 1e-4)}[a.stage]
if a.variant == "dlinear": D["lr"] = 1e-4
for k, v in D.items():
    if getattr(a, k) is None: setattr(a, k, v)
domains = [a.domain] if a.stage == "A" else a.domains.split(",")
bcfg = None
if a.stage == "C":   # the backbone architecture is inherited from the B run being specialised
    bcfg = json.load(open(ROOT / "runs" / a.init / "config.json"))
    for k in ("llm", "n_layers", "random_init", "prompt_len", "llm_dropout", "seq_len", "pred_len", "llm_bf16", "grad_ckpt", "match_scale"):
        if k == "n_layers" and a.larger_llm: continue
        if k in bcfg: setattr(a, k, bcfg[k])
assert all(d in DOMAINS for d in domains), domains
llm_tag = (a.llm.split("/")[-1] + ("-rand" if a.random_init else "") + (f"-L{a.n_layers}" if a.n_layers else "")
           + (f"-P{a.prompt_len}" if a.prompt_len != 16 else "") + ("-do" if a.llm_dropout else "") + ("-ms" if a.match_scale else ""))
if a.run_id is None:
    a.run_id = {"A": f"A_{a.variant if a.variant != 'llm' else llm_tag}_{a.domain}",
                "B": f"B_{llm_tag}", "C": f"C{a.mode}_{a.init}"}[a.stage]
    if a.tag: a.run_id += f"_{a.tag}"
    if a.seed != 2021: a.run_id += f"_s{a.seed}"
OUT = ROOT / "runs" / a.run_id
if (OUT / "metrics.json").exists():
    print(f"skip {a.run_id} (done)"); sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
K = len(domains)

# ---- data
t_start = time.time()
S = {d: {s: Split(d, s, a.seq_len, a.pred_len, dev) for s in ("train", "val", "test")} for d in domains}
VAL = {d: S[d]["val"].indices(a.val_samples, seed=0) for d in domains}
print(f"[{a.run_id}] " + ", ".join(f"{d}: train={len(S[d]['train'])} test={len(S[d]['test'])}" for d in domains), flush=True)

# ---- model
model = None
if a.variant == "dlinear":
    model = DLinear(a.seq_len, a.pred_len).to(dev)
elif a.variant in ("llm", "none"):
    llm = a.llm if a.variant == "llm" else None
    model = Forecaster(llm, a.n_layers or None, a.seq_len, a.pred_len, prompt_len=a.prompt_len,
                       random_init=a.random_init, llm_dropout=a.llm_dropout,
                       llm_bf16=a.llm_bf16, grad_ckpt=a.grad_ckpt,
                       match_scale=a.match_scale).to(dev)
    if a.stage == "C":
        src = ROOT / "runs" / a.init   # domains not in bcfg["domains"] are held out (B never saw them)
        model.load_state_dict(torch.load(src / "weights.pt", map_location=dev), strict=False)
        for q in model.parameters(): q.requires_grad = False
        if a.mode in ("prompt", "both"):
            model.expand(n_prompts=K); model.prompts.requires_grad = True
        if a.mode in ("head", "both"):
            model.expand(n_heads=K)
            for q in model.heads.parameters(): q.requires_grad = True
added_per_domain = 0
if model is not None:
    params_trainable = n_trainable(model)
    added_per_domain = params_trainable // K if a.stage == "C" else params_trainable
    print(f"trainable={params_trainable:,}  ({added_per_domain:,} per domain)  lr={a.lr}", flush=True)
else:
    params_trainable = 0


def dom_index(k):  # index into prompt/head tables (stage C) or 0 (shared)
    return k


@torch.no_grad()
def evaluate(d, k, split, idx=None, per_step=False):
    if model is not None: model.eval()
    sp = S[d][split]
    idx = sp.indices() if idx is None else idx
    se = ae = 0.0; n = 0
    st_se = torch.zeros(a.pred_len, device=dev); st_ae = st_se.clone()
    for x, y in sp.batches(idx, a.eval_batch):
        if model is None:
            pred = x[:, -1:].expand_as(y)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, dom_index(k))
            pred = pred.float()
        e = pred - y
        se += (e ** 2).sum().item(); ae += e.abs().sum().item(); n += e.numel()
        if per_step: st_se += (e ** 2).sum(0); st_ae += e.abs().sum(0)
    r = {"mse": se / n, "mae": ae / n}
    if per_step:
        rows = n / a.pred_len
        r["mse_per_step"] = (st_se / rows).tolist(); r["mae_per_step"] = (st_ae / rows).tolist()
    return r


def snapshot():
    return {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("llm.")}


log = open(OUT / "log.jsonl", "a")
epochs_run = 0
if model is not None:
    if a.mode == "both":   # two learning rates: prompt 1e-3 (best for prompts), head 1e-4 (best for heads)
        opt = torch.optim.Adam([{"params": [model.prompts], "lr": 1e-3},
                                {"params": list(model.heads.parameters()), "lr": 1e-4}])
    else:
        opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=a.lr)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    cpu_gen = torch.Generator().manual_seed(a.seed)
    steps = a.epochs * sum(math.ceil(min(a.samples, len(S[d]["train"])) / a.batch) for d in domains)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=a.lr * 0.01)
    # model selection: B -> mean val MSE over domains; A/C -> per domain (C keeps each domain's best slot)
    best = {d: float("inf") for d in domains}; best_mean = float("inf")
    best_state = snapshot(); bad = 0
    if a.stage == "C":   # start from the shared model's own val score: C can only replace B where it helps
        best = {d: evaluate(d, k, "val", VAL[d])["mse"] for k, d in enumerate(domains)}
        print("  start (B) val: " + " ".join(f"{d}={v:.3f}" for d, v in best.items()), flush=True)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time()
        plan = []                                   # domain-homogeneous batches, shuffled across domains
        for k, d in enumerate(domains):
            idx = S[d]["train"].indices(min(a.samples, len(S[d]["train"])), generator=gen)
            plan += [(k, d, idx[s:s + a.batch]) for s in range(0, len(idx), a.batch)]
        order = torch.randperm(len(plan), generator=cpu_gen).tolist()
        tot = 0.0
        for j in order:
            k, d, bi = plan[j]
            x, y = S[d]["train"].gather(bi)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.mse_loss(model(x, dom_index(k)).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        val = {d: evaluate(d, k, "val", VAL[d])["mse"] for k, d in enumerate(domains)}
        mean_val = float(np.mean(list(val.values()))); epochs_run = ep
        improved = []
        if a.stage == "C":                          # per-domain slot selection
            cur = snapshot()
            for k, d in enumerate(domains):
                if val[d] < best[d]:
                    best[d] = val[d]; improved.append(d)
                    for name in cur:
                        if a.mode in ("prompt", "both") and name == "prompts":
                            best_state[name][k] = cur[name][k]
                        elif a.mode in ("head", "both") and name.startswith(f"heads.{k}."):
                            best_state[name] = cur[name]
        elif mean_val < best_mean:
            best_mean = mean_val; best_state = snapshot(); improved = domains
            best = dict(val)
        bad = 0 if improved else bad + 1
        rec = {"epoch": ep, "train_mse": tot / len(plan), "val_mse": val, "val_mean": mean_val,
               "improved": improved, "sec": round(time.time() - t0, 1),
               "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"  ep {ep} train={rec['train_mse']:.4f} val_mean={mean_val:.4f} "
              + " ".join(f"{d}={v:.3f}" for d, v in val.items())
              + f" | {rec['sec']:.0f}s {rec['vram_gb']}G {'*' if improved else ''}", flush=True)
        if bad >= a.patience:
            print("  early stop", flush=True); break
    model.load_state_dict(best_state, strict=False)
    torch.save(best_state, OUT / "weights.pt")

# ---- final test (all test windows; strided window starts for very large test sets, see --test_stride)
STRIDE = {kv.split(":")[0]: int(kv.split(":")[1]) for kv in a.test_stride.split(",") if kv}
res = {}
for k, d in enumerate(domains):
    st = STRIDE.get(d, 1)
    t = evaluate(d, k, "test", S[d]["test"].strided(st), per_step=True)
    res[d] = {"test_mse": t["mse"], "test_mae": t["mae"], "test_stride": st,
              "val_mse": evaluate(d, k, "val", VAL[d])["mse"],
              "mse_per_step": t["mse_per_step"], "mae_per_step": t["mae_per_step"]}
    if a.full_test_too and st > 1:
        f = evaluate(d, k, "test")
        res[d].update(test_mse_full=f["mse"], test_mae_full=f["mae"])
        print(f"  {d} full test MSE={f['mse']:.4f} (stride {st}: {t['mse']:.4f})", flush=True)
    print(f"RESULT {a.run_id} {d:12s} test MSE={t['mse']:.4f} MAE={t['mae']:.4f}", flush=True)

code_md5 = hashlib.md5(b"".join(f.read_bytes() for f in (ROOT / n for n in ("data.py", "model.py", "train.py")))).hexdigest()[:10]
try:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
except Exception:
    commit = "?"
cfg = {**vars(a), "domains": domains, "llm_tag": llm_tag,
       "heldout": [d for d in domains if bcfg and d not in bcfg["domains"]]}
json.dump(cfg, open(OUT / "config.json", "w"), indent=2)
row = {"run_id": a.run_id, "finished": datetime.now().isoformat(timespec="seconds"), "stage": a.stage,
       "variant": a.variant, "mode": a.mode if a.stage == "C" else None, "llm": llm_tag if a.variant == "llm" else a.variant,
       "init": a.init, "seed": a.seed, "heldout": cfg["heldout"], "lr": a.lr, "domains": domains, "params_trainable": params_trainable,
       "params_added_per_domain": added_per_domain, "epochs": epochs_run,
       "minutes": round((time.time() - t_start) / 60, 1), "git_commit": commit, "code_md5": code_md5,
       "note": a.note, "results": {d: {k: v for k, v in r.items() if "per_step" not in k} for d, r in res.items()}}
json.dump({**row, "results": res}, open(OUT / "metrics.json", "w"), indent=2)
with open(ROOT / "runs" / "ledger.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
print(f"DONE {a.run_id} in {row['minutes']} min", flush=True)

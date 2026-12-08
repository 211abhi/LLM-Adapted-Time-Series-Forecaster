"""Collect model_2/runs/*/*/metrics.json -> summary table + figures in model_2/runs/report/.
Usage: python model_2/report.py [--H 96]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from data import ETTSplit
from model import Model2, DLinear

ap = argparse.ArgumentParser(); ap.add_argument("--H", type=int, default=96); A = ap.parse_args()
OUT = ROOT / "runs" / "report"; OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
ORDER = ["gpt2", "gpt2_ln", "gpt2_random", "attn", "none", "dlinear", "persistence"]
NAME = {"gpt2": "Model 2 (GPT-2 frozen)", "gpt2_ln": "Model 2 (GPT-2, LN+pos trainable)",
        "gpt2_random": "Ablation: random-init GPT-2", "attn": "Ablation: 1 attention layer",
        "none": "Ablation: no LLM", "dlinear": "DLinear (ours)", "persistence": "Persistence"}
# Published (multivariate, L=336, H=96): DLinear (AAAI'23), PatchTST/64 (ICLR'23), GPT4TS/OFA (NeurIPS'23)
PUBLISHED = {"ETTh1": {"DLinear": (0.375, 0.399), "PatchTST": (0.370, 0.400), "GPT4TS": (0.376, 0.397)},
             "ETTh2": {"DLinear": (0.289, 0.353), "PatchTST": (0.274, 0.337), "GPT4TS": (0.285, 0.342)},
             "ETTm1": {"DLinear": (0.299, 0.343), "PatchTST": (0.293, 0.346), "GPT4TS": (0.292, 0.346)},
             "ETTm2": {"DLinear": (0.167, 0.260), "PatchTST": (0.166, 0.256), "GPT4TS": (0.173, 0.262)}}

R = {}
for d in DATASETS:
    for v in ORDER:
        f = ROOT / "runs" / f"{d}_H{A.H}" / v / "metrics.json"
        if f.exists(): R.setdefault(d, {})[v] = json.load(open(f))

# ── table
lines = [f"| Model (H={A.H}) | " + " | ".join(f"{d} MSE | {d} MAE" for d in DATASETS) + " | trainable params |",
         "|---|" + "---|---|" * len(DATASETS) + "---|"]
for v in ORDER:
    if not any(v in R.get(d, {}) for d in DATASETS): continue
    cells = []
    for d in DATASETS:
        m = R.get(d, {}).get(v)
        if m is None: cells += ["–", "–"]; continue
        best_mse = min(x["test_mse"] for k, x in R[d].items() if k != "persistence")
        b = "**" if abs(m["test_mse"] - best_mse) < 1e-9 else ""
        cells += [f"{b}{m['test_mse']:.3f}{b}", f"{m['test_mae']:.3f}"]
    pt = next((R[d][v]["params_trainable"] for d in DATASETS if v in R.get(d, {})), 0)
    lines.append(f"| {NAME[v]} | " + " | ".join(cells) + f" | {pt / 1e6:.2f}M |")
for ref in ["DLinear", "PatchTST", "GPT4TS"]:
    lines.append(f"| *{ref} (published)* | " + " | ".join(f"*{PUBLISHED[d][ref][0]:.3f}* | *{PUBLISHED[d][ref][1]:.3f}*"
                                                       for d in DATASETS) + " | |")
table = "\n".join(lines); (OUT / "results_table.md").write_text(table + "\n"); print(table)

# ── style (reference palette; neutral gray = persistence / references)
COL = {"gpt2": "#2a78d6", "gpt2_ln": "#6250d6", "gpt2_random": "#eb6834", "attn": "#eda100",
       "none": "#1baf7a", "dlinear": "#e87ba4", "persistence": "#8a8984"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160})

# Fig 1: ETTh1 ablation (horizontal bars, sorted)
if "ETTh1" in R:
    vs = [v for v in ORDER if v in R["ETTh1"] and v != "persistence"]
    vs.sort(key=lambda v: R["ETTh1"][v]["test_mse"])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(vs) + 1.6))
    y = np.arange(len(vs))[::-1]
    ax.barh(y, [R["ETTh1"][v]["test_mse"] for v in vs], color=[COL[v] for v in vs], height=0.7, zorder=2)
    for yi, v in zip(y, vs):
        ax.annotate(f"{R['ETTh1'][v]['test_mse']:.3f}", (R["ETTh1"][v]["test_mse"], yi), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    for ref, ls in [("PatchTST", ":"), ("GPT4TS", "--")]:
        ax.axvline(PUBLISHED["ETTh1"][ref][0], color=INK2, ls=ls, lw=1,
                   label=f"{ref} (published) = {PUBLISHED['ETTh1'][ref][0]:.3f}")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_yticks(y, [NAME[v] for v in vs]); ax.set_xlabel(f"Test MSE (lower is better), ETTh1, H={A.H}")
    lo = min(R["ETTh1"][v]["test_mse"] for v in vs); ax.set_xlim(lo * 0.9, max(R["ETTh1"][v]["test_mse"] for v in vs) * 1.06)
    ax.set_title("ETTh1 ablation: does the frozen LLM help?", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig1_etth1_ablation.png"); plt.close(fig)

# Fig 2: all datasets, main vs no-LLM vs DLinear, with published markers
vs = [v for v in ["gpt2", "none", "dlinear"] if any(v in R.get(d, {}) for d in DATASETS)]
ds = [d for d in DATASETS if d in R]
fig, axes = plt.subplots(1, len(ds), figsize=(3.2 * len(ds), 3.6))
axes = np.atleast_1d(axes)
for ax, d in zip(axes, ds):
    have = [v for v in vs if v in R[d]]
    ax.bar(range(len(have)), [R[d][v]["test_mse"] for v in have], color=[COL[v] for v in have], width=0.7, zorder=2)
    for i, v in enumerate(have):
        ax.annotate(f"{R[d][v]['test_mse']:.3f}", (i, R[d][v]["test_mse"]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    ax.axhline(PUBLISHED[d]["GPT4TS"][0], color=INK2, ls="--", lw=1)
    ax.set_xticks(range(len(have)), [NAME[v].replace("Model 2 (GPT-2 frozen)", "Model 2").replace("Ablation: ", "")
                                     .replace(" (ours)", "") for v in have], fontsize=8.5)
    vals = [R[d][v]["test_mse"] for v in have] + [PUBLISHED[d]["GPT4TS"][0]]
    ax.set_ylim(min(vals) * 0.85, max(vals) * 1.08); ax.set_title(d, loc="left", color=INK)
axes[0].set_ylabel(f"Test MSE, H={A.H}")
fig.suptitle("Model 2 vs. no-LLM ablation vs. DLinear  (dashed = GPT4TS published)", x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(OUT / "fig2_all_datasets.png"); plt.close(fig)

# Fig 3: per-step MSE, ETTh1 variants
if "ETTh1" in R:
    fig, ax = plt.subplots(figsize=(8, 4))
    for v in ORDER:
        if v in R["ETTh1"] and v != "persistence":
            ax.plot(np.arange(1, A.H + 1), R["ETTh1"][v]["mse_per_step"], color=COL[v], lw=2, label=NAME[v])
    ax.set_xlabel("horizon step (1 h)"); ax.set_ylabel("Test MSE"); ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"ETTh1: error by horizon step (H={A.H})", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig3_etth1_mse_by_step.png"); plt.close(fig)

# Fig 4: example forecasts on OT (channel 6) for each dataset, from saved checkpoints
fig, axes = plt.subplots(2, 2, figsize=(12, 6.5)); drawn = False
for ax, d in zip(axes.flat, DATASETS):
    ck = {v: ROOT / "runs" / f"{d}_H{A.H}" / v / "best.pt" for v in ["gpt2", "dlinear"]}
    if not all(p.exists() for p in ck.values()): ax.set_visible(False); continue
    te = ETTSplit(d, "test", 336, A.H, "cuda")
    w = te.n_windows // 2; idx = torch.tensor([w * te.C + (te.C - 1)], device="cuda")   # OT channel, mid-test
    x, y = te.gather(idx)
    preds = {}
    for v, p in ck.items():
        m = (Model2(336, A.H, backbone="gpt2") if v == "gpt2" else DLinear(336, A.H)).cuda()
        m.load_state_dict(torch.load(p, map_location="cuda")); m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): preds[v] = m(x).float()[0].cpu().numpy()
        del m; torch.cuda.empty_cache()
    xs, ys = x[0].cpu().numpy(), y[0].cpu().numpy()
    ax.plot(np.arange(-167, 1), xs[-168:], color=INK, lw=1.4, label="History")
    ax.plot(np.arange(1, A.H + 1), ys, color=INK, lw=1.4, ls=":", label="Actual")
    for v in preds: ax.plot(np.arange(1, A.H + 1), preds[v], color=COL[v], lw=2, label=NAME[v])
    ax.axvline(0.5, color=INK2, lw=0.8); ax.set_title(f"{d} - OT, mid-test window", loc="left", color=INK)
    ax.set_xlabel("steps"); ax.set_ylabel("z-scored OT"); drawn = True
if drawn:
    h, l = next(a for a in axes.flat if a.get_visible()).get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "fig4_example_forecasts.png")
plt.close(fig)
print(f"\nreport -> {OUT}")

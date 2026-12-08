"""Build the Model 3 record + report from model_3/runs/ledger.jsonl.

Outputs (model_3/runs/report/):
  results.md          main table (test MSE / MAE per domain, params per domain, gap closed by prompts)
  fig1_per_domain.png A vs B vs C-head vs C-prompt per domain
  fig2_params_vs_mse.png   the claim: added parameters per domain vs mean test MSE
and model_3/EXPERIMENTS.md: every run ever recorded (id, time, config, params, scores, commit, code hash).

  python model_3/report.py [--llm gpt2-L6]
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import ALL, DOMAINS

ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="gpt2-L6"); A = ap.parse_args()
OUT = ROOT / "runs" / "report"; OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(ROOT / "runs" / "ledger.jsonl")] if (ROOT / "runs" / "ledger.jsonl").exists() else []
by_id = {r["run_id"]: r for r in rows}                      # last write wins


def per_domain(prefix_fmt, d):
    r = by_id.get(prefix_fmt.format(d=d))
    return r["results"][d] if r else None


def method_scores(key):
    """dict domain -> result for a method key."""
    L = A.llm
    out = {}
    for d in ALL:
        if key == "persistence": res = per_domain("A_persistence_{d}", d)
        elif key == "none": res = per_domain("A_none_{d}", d)
        elif key == "dlinear":          # lr picked on validation
            c = [per_domain(f"A_dlinear_lr{lr}_{{d}}", d) for lr in ("1e-4", "5e-3")]
            c = [x for x in c if x]; res = min(c, key=lambda x: x["val_mse"]) if c else None
        elif key == "A": res = per_domain(f"A_{L}_{{d}}", d)
        elif key == "B": res = (by_id.get(f"B_{L}") or {}).get("results", {}).get(d)
        elif key == "Cprompt": res = (by_id.get(f"Cprompt_B_{L}") or {}).get("results", {}).get(d)
        elif key == "Chead": res = (by_id.get(f"Chead_B_{L}") or {}).get("results", {}).get(d)
        if res: out[d] = res
    return out


def params(key):
    """(added per domain, total for all 7 domains)"""
    L = A.llm; K = len(ALL)
    g = lambda rid: by_id.get(rid, {})
    if key == "A":
        p = g(f"A_{L}_ETTh1").get("params_trainable"); return (p, p * K if p else None)
    if key == "none":
        p = g("A_none_ETTh1").get("params_trainable"); return (p, p * K if p else None)
    if key == "dlinear":
        p = g("A_dlinear_lr1e-4_ETTh1").get("params_trainable"); return (p, p * K if p else None)
    b = g(f"B_{L}").get("params_trainable")
    if key == "B": return (0, b)
    if key in ("Cprompt", "Chead"):
        p = g(f"{key}_B_{L}").get("params_added_per_domain"); return (p, (b or 0) + (p or 0) * K if p else None)
    return (0, 0)


METHODS = [("persistence", "Persistence"), ("dlinear", "DLinear (per domain)"), ("none", "A: per domain, no LLM"),
           ("A", "A: per domain (encoder+prompt+head)"), ("B", "B: one shared model"),
           ("Chead", "C-head: B + new head per domain"), ("Cprompt", "C-prompt: B + new soft prompt per domain")]
SCORES = {k: method_scores(k) for k, _ in METHODS}
PUBLISHED = {  # multivariate, L=336 (DLinear, PatchTST/64) / GPT4TS, H=96 ; MSE, MAE
    "PatchTST": {"ETTh1": (0.370, 0.400), "ETTh2": (0.274, 0.337), "ETTm1": (0.293, 0.346), "ETTm2": (0.166, 0.256),
                 "Weather": (0.149, 0.198), "Electricity": (0.129, 0.222)},
    "GPT4TS": {"ETTh1": (0.376, 0.397), "ETTh2": (0.285, 0.342), "ETTm1": (0.292, 0.346), "ETTm2": (0.173, 0.262),
               "Weather": (0.162, 0.212), "Electricity": (0.139, 0.238)},
    "DLinear": {"ETTh1": (0.375, 0.399), "ETTh2": (0.289, 0.353), "ETTm1": (0.299, 0.343), "ETTm2": (0.167, 0.260),
                "Weather": (0.176, 0.237), "Electricity": (0.140, 0.237), "Exchange": (0.081, 0.203)}}


def fmt_p(p):
    if p is None: return "–"
    return "0" if p == 0 else (f"{p / 1e6:.2f}M" if p >= 1e5 else f"{p / 1e3:.1f}k")


# ── main table
H = "| Method | " + " | ".join(ALL) + " | mean | added per domain | total (7 domains) |"
lines = ["## Test MSE / MAE (H=96, L=336, LLM = " + A.llm + ")", "", H, "|---|" + "---|" * (len(ALL) + 3)]
for key, name in METHODS:
    s = SCORES[key]
    if not s: continue
    cells = [f"{s[d]['test_mse']:.3f} / {s[d]['test_mae']:.3f}" if d in s else "–" for d in ALL]
    mean = f"{np.mean([s[d]['test_mse'] for d in ALL]):.3f}" if len(s) == len(ALL) else "–"
    pa, pt = params(key)
    lines.append(f"| {name} | " + " | ".join(cells) + f" | {mean} | {fmt_p(pa)} | {fmt_p(pt)} |")
for ref, v in PUBLISHED.items():
    lines.append(f"| *{ref} (published)* | " + " | ".join(f"*{v[d][0]:.3f} / {v[d][1]:.3f}*" if d in v else "–"
                                                         for d in ALL) + " | | | |")
# gap closed: how much of the B -> A gap each specialisation recovers (100% = as good as separate models)
for key, name in [("Cprompt", "C-prompt"), ("Chead", "C-head")]:
    if SCORES[key] and SCORES["A"] and SCORES["B"]:
        cells = []
        for d in ALL:
            if all(d in SCORES[m] for m in (key, "A", "B")):
                b, a_, c = (SCORES[m][d]["test_mse"] for m in ("B", "A", key))
                cells.append(f"{100 * (b - c) / (b - a_):.0f}%" if abs(b - a_) > 1e-4 else f"(B≈A) Δ{c - b:+.3f}")
            else: cells.append("–")
        lines.append(f"| gap B→A closed by {name} | " + " | ".join(cells) + " | | | |")
lines += ["", "Electricity test uses every 4th window start (all 321 channels); see EXPERIMENTS.md for the "
          "full-test check. DLinear lr picked on validation from {1e-4, 5e-3}. Single seed (2021)."]
table = "\n".join(lines); (OUT / "results.md").write_text(table + "\n", encoding="utf-8"); print(table)

# ── figures
COL = {"A": "#2a78d6", "B": "#eda100", "Chead": "#e87ba4", "Cprompt": "#1baf7a", "none": "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160})
NAME = dict(METHODS)
keys = [k for k in ("A", "B", "Chead", "Cprompt") if SCORES[k]]
if keys:
    fig, axes = plt.subplots(1, len(ALL), figsize=(2.3 * len(ALL), 3.8))
    for ax, d in zip(axes, ALL):
        have = [k for k in keys if d in SCORES[k]]
        v = [SCORES[k][d]["test_mse"] for k in have]
        ax.bar(range(len(have)), v, color=[COL[k] for k in have], width=0.72, zorder=2)
        for i, x in enumerate(v):
            ax.annotate(f"{x:.3f}", (i, x), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        if d in SCORES["dlinear"]:
            ax.axhline(SCORES["dlinear"][d]["test_mse"], color=INK2, ls="--", lw=1)
        ax.set_xticks([]); ax.set_title(d, loc="left", fontsize=10, color=INK)
        if v: ax.set_ylim(min(v) * 0.85, max(v) * 1.08)
    axes[0].set_ylabel("Test MSE (lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in keys] + [plt.Line2D([], [], color=INK2, ls="--")]
    fig.legend(handles, [NAME[k] for k in keys] + ["DLinear (per domain)"], loc="lower center", ncol=3, fontsize=8.5)
    fig.suptitle(f"Per-domain test MSE, H=96 ({A.llm} frozen)", x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95)); fig.savefig(OUT / "fig1_per_domain.png"); plt.close(fig)

full = [k for k in ("B", "Cprompt", "Chead", "A", "none", "dlinear") if len(SCORES[k]) == len(ALL)]
if full:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k in full:
        pa, _ = params(k); x = max(pa or 0, 1)
        y = np.mean([SCORES[k][d]["test_mse"] for d in ALL])
        c = COL.get(k, "#8a8984")
        ax.scatter([x], [y], s=90, color=c, zorder=3, edgecolor="white", linewidth=2)
        ax.annotate(NAME[k].split(":")[0] if k not in ("none", "dlinear") else NAME[k], (x, y), xytext=(8, 4),
                    textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.5, 1e8); ax.set_xlabel("trainable parameters added per domain (log; B = 0 shown at 1)")
    ax.set_ylabel("mean test MSE over 7 domains")
    ax.set_title("Cost of specialising to a domain vs. accuracy", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig2_params_vs_mse.png"); plt.close(fig)

# ── experiment record
E = ["# Model 3 experiment record", "", "Auto-generated from `runs/ledger.jsonl` by `report.py` — one row per finished run.", "",
     "| finished | run_id | stage | model | trainable | added/domain | epochs | min | mean test MSE | commit | code | note |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    m = np.mean([v["test_mse"] for v in r["results"].values()])
    E.append(f"| {r['finished']} | {r['run_id']} | {r['stage']}{('-' + r['mode']) if r.get('mode') else ''} | {r['llm']} | "
             f"{fmt_p(r['params_trainable'])} | {fmt_p(r['params_added_per_domain'])} | {r['epochs']} | {r['minutes']} | "
             f"{m:.4f} | {r['git_commit']} | {r['code_md5']} | {r.get('note', '')} |")
chk = [(r["run_id"], d, v) for r in rows for d, v in r["results"].items() if "test_mse_full" in v]
if chk:
    E += ["", "## Strided vs full test set (validates the Electricity stride)", "",
          "| run | domain | MSE stride | MSE full | rel. diff |", "|---|---|---|---|---|"]
    E += [f"| {rid} | {d} | {v['test_mse']:.4f} | {v['test_mse_full']:.4f} | "
          f"{100 * (v['test_mse'] / v['test_mse_full'] - 1):+.2f}% |" for rid, d, v in chk]
(ROOT / "EXPERIMENTS.md").write_text("\n".join(E) + "\n", encoding="utf-8")
print(f"\nreport -> {OUT}   record -> {ROOT / 'EXPERIMENTS.md'}")

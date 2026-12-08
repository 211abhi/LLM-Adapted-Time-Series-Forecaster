"""Comparison charts across Models 1-3, from the recorded results (no training, no GPU).

    python model_3/plot_comparison.py      -> writes comparison_plots/*.png

Sources: model_3/runs/ledger.jsonl and <run>/{metrics.json, log.jsonl}, model_2/runs/*/*/metrics.json,
runs/local/zeroshot/zeroshot_metrics.json. Model 1 probe MAEs are not stored in any file, so those three
values come from the session log (see EFFECTS below).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parent.parent
M3 = ROOT / "model_3" / "runs"
M2 = ROOT / "model_2" / "runs"
OUT = ROOT / "comparison_plots"
OUT.mkdir(exist_ok=True)

D = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Exchange"]
ETT = D[:4]

# palette (validated with the dataviz skill's validate_palette.js, --pairs all, first three slots)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RED = "#e34948"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
NEUTRAL = "#b5b3ab"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", [RED, "#f0efec", BLUE])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": INK,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "figure.dpi": 150,
})

# ---- data
R = {}
for line in open(M3 / "ledger.jsonl", encoding="utf-8"):
    row = json.loads(line)
    R[row["run_id"]] = row


def v(run, dom, key="test_mse"):
    return R[run]["results"][dom][key]


def mean(run, key="test_mse"):
    return float(np.mean([v(run, d, key) for d in D]))


def per_domain(prefix, dom, key="test_mse"):
    return v(f"{prefix}_{dom}", dom, key)


def mean_a(prefix, key="test_mse"):
    return float(np.mean([per_domain(prefix, d, key) for d in D]))


def m2(ds, variant):
    return json.load(open(M2 / f"{ds}_H96" / variant / "metrics.json"))


def save(fig, name, note=None, rect=None):
    w, h = fig.get_size_inches()
    bottom = 0.08 / h
    if note:   # footnote and heading space are set in inches, so they stay clear at any figure height
        fig.text(0.012, 0.09 / h, note, fontsize=8.5, color=MUTED, ha="left", va="bottom", wrap=True)
        bottom = (0.62 if len(note) > w * 15.5 else 0.42) / h
    fig.tight_layout(rect=(0, bottom, 1, getattr(fig, "_top", 1.0)))
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)
    print("wrote", name)


def title(ax_or_fig, main, sub=None):
    if hasattr(ax_or_fig, "suptitle"):
        h = ax_or_fig.get_size_inches()[1]
        ax_or_fig.suptitle(main, fontsize=14, fontweight="semibold", x=0.012, ha="left", color=INK, y=1 - 0.07 / h)
        if sub:
            ax_or_fig.text(0.012, 1 - 0.56 / h, sub, fontsize=10, color=INK2, ha="left", va="bottom")
        ax_or_fig._top = 1 - 0.68 / h
    else:
        ax_or_fig.set_title(main, loc="left", fontsize=11.5, fontweight="semibold", color=INK, pad=8)


HEADROOM = (0, 0.02, 1, 0.91)
SEED = "Single seed (2021), forecast horizon 96 unless stated."


# ---- 1. generations
def fig_generations():
    z = json.load(open(ROOT / "runs/local/zeroshot/zeroshot_metrics.json"))
    m1 = [z[d]["LLM pipeline (fixed, ETTh1 weights)"]["skill_vs_persistence_pct"] for d in ETT]
    m2s = [(1 - m2(d, "gpt2")["test_mae"] / m2(d, "persistence")["test_mae"]) * 100 for d in ETT]
    m3s = [(1 - v("Cprompt_B_gpt2-L6_lr3e-3", d, "test_mae") / v(f"A_persistence_{d}", d, "test_mae")) * 100 for d in ETT]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(4); w = 0.26
    for i, (vals, c, lab) in enumerate([(m1, NEUTRAL, "Model 1: one token, regime encoder, CMA-ES (fixed, ETTh1 weights, 24 steps)"),
                                        (m2s, BLUE, "Model 2: patches and RevIN, trained on each dataset"),
                                        (m3s, ORANGE, "Model 3: shared model + 12k prompt per domain")]):
        bars = ax.bar(x + (i - 1) * w, vals, w - 0.03, color=c, label=lab)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + (1.2 if val >= 0 else -1.2), f"{val:+.0f}%", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=9, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(-0.47, 1, "persistence", fontsize=8.5, color=MUTED, ha="left", va="bottom")
    ax.set_xticks(x, ETT); ax.set_ylabel("MAE improvement over persistence (%)"); ax.grid(axis="x", visible=False)
    ax.set_ylim(-30, 66)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, fontsize=9.5)
    title(fig, "The redesign took the architecture from no skill to real skill", "Skill against repeating the last value, by generation")
    save(fig, "01_generations_skill.png", "Not like for like: Model 1 used a different protocol, horizon and normalisation, so only the skill against persistence can be compared. " + SEED, )


# ---- 2. every change
def fig_effects():
    g = "gpt2-L6"
    p = "Cprompt_B_gpt2-L6"
    m2mean = lambda var: np.mean([m2(d, var)["test_mse"] for d in ETT])
    # (group, label, before, after)
    rows = [
        ("Model 1 fixes", "Predict change, not raw value (probe MAE)", 0.0546, 0.0270),
        ("Model 1 fixes", "CMA-ES search with ridge fitness (probe MAE)", 0.0270, 0.0263),
        ("Model 2 backbone", "Pretrained instead of random GPT-2 (ETTh1)", m2("ETTh1", "gpt2_random")["test_mse"], m2("ETTh1", "gpt2")["test_mse"]),
        ("Model 2 backbone", "Add frozen GPT-2 to no-LLM model (4 ETT)", m2mean("none"), m2mean("gpt2")),
        ("Model 2 backbone", "Train GPT-2's LayerNorm and positions (ETTh1)", m2("ETTh1", "gpt2")["test_mse"], m2("ETTh1", "gpt2_ln")["test_mse"]),
        ("Model 2 backbone", "One attention layer instead of GPT-2 (ETTh1)", m2("ETTh1", "gpt2")["test_mse"], m2("ETTh1", "attn")["test_mse"]),
        ("Model 3 adaptation", "Pretrained instead of random, shared model", mean("B_gpt2-rand-L6"), mean("B_gpt2-L6")),
        ("Model 3 adaptation", "New 12k prompts on shared model", mean("B_gpt2-L6"), mean(p)),
        ("Model 3 adaptation", "New 3.1M heads on shared model", mean("B_gpt2-L6"), mean("Chead_B_gpt2-L6")),
        ("Model 3 adaptation", "Prompt on never-seen Weather", v("Z_B_gpt2-L6_ho", "Weather"), v("Cprompt_B_gpt2-L6_ho", "Weather")),
        ("Model 3 adaptation", "Prompt on never-seen Exchange", v("Z_B_gpt2-L6_ho", "Exchange"), v("Cprompt_B_gpt2-L6_ho", "Exchange")),
        ("Model 3 tuning", "Prompt learning rate 1e-3 to 3e-3", mean(p), mean(p + "_lr3e-3")),
        ("Model 3 tuning", "Prompt length 16 to 32 tokens", mean(p), mean("Cprompt_B_gpt2-L6-P32")),
        ("Model 3 tuning", "Dropout on in GPT-2, separate models", mean_a("A_gpt2-L6"), mean_a("A_gpt2-L6-do")),
        ("Bigger LLMs", "GPT-2: 6 to 12 layers, shared", mean(f"B_{g}-ms_S"), mean("B_gpt2-ms_S")),
        ("Bigger LLMs", "GPT-2: 12 layers to medium, shared", mean("B_gpt2-ms_S"), mean("B_gpt2-medium-ms_S")),
        ("Bigger LLMs", "SmolLM2: 135M to 360M, shared", mean("B_SmolLM2-135M-ms_S"), mean("B_SmolLM2-360M-ms_S")),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 8.4))
    ypos, labels, y, last = [], [], 0, None
    for grp, lab, a, b in rows:
        if grp != last:
            ax.text(-59, y - 0.15, grp, fontsize=10.5, fontweight="semibold", color=INK, va="center", ha="right")
            y += 1; last = grp
        pct = (b - a) / a * 100
        ax.barh(y, pct, 0.68, color=BLUE if pct < 0 else RED)
        ax.text(pct + (-0.8 if pct < 0 else 0.8), y, f"{pct:+.1f}%", va="center", ha="right" if pct < 0 else "left", fontsize=9, color=INK2)
        ypos.append(y); labels.append(lab); y += 1
    ax.set_yticks(ypos, labels, fontsize=9.5); ax.set_ylim(y - 0.3, -0.7)
    ax.axvline(0, color=INK2, lw=1); ax.grid(axis="y", visible=False); ax.set_xlim(-58, 32)
    ax.set_xlabel("Change in error (%).  Blue = less error, red = more error")
    title(fig, "What each change did to the error", "Largest gains came from fixes, pretraining and adaptation. Bigger LLMs and tuning did little")
    save(fig, "02_effect_of_each_change.png", "Each row compares the two runs named, on its own protocol, so compare direction and rough size across groups, not exact values. Test MSE unless stated. " + SEED, rect=HEADROOM)


# ---- 3. model 2
def fig_model2():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw=dict(width_ratios=[1.05, 1]))
    variants = [("none", "No LLM"), ("dlinear", "DLinear"), ("gpt2", "GPT-2, frozen"), ("gpt2_ln", "GPT-2, LayerNorm trainable"),
                ("gpt2_random", "Random GPT-2, frozen"), ("attn", "One attention layer"), ("persistence", "Persistence")]
    vals = [m2("ETTh1", k)["test_mse"] for k, _ in variants]
    y = np.arange(len(vals))
    colors = [BLUE if k == "gpt2" else NEUTRAL for k, _ in variants]
    a.barh(y, vals, 0.68, color=colors)
    for i, val in enumerate(vals):
        a.text(val + 0.015, i, f"{val:.3f}", va="center", fontsize=9.5, color=INK2)
    a.set_yticks(y, [n for _, n in variants]); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xlim(0, 1.5); a.set_xlabel("ETTh1 test MSE")
    title(a, "Middle of the model, ETTh1")
    x = np.arange(4); w = 0.26
    for i, (k, c, lab) in enumerate([("gpt2", BLUE, "GPT-2, frozen"), ("none", ORANGE, "No LLM"), ("dlinear", AQUA, "DLinear")]):
        vs = [m2(d, k)["test_mse"] for d in ETT]
        bars = b.bar(x + (i - 1) * w, vs, w - 0.03, color=c, label=lab)
        for bb, val in zip(bars, vs):
            b.text(bb.get_x() + bb.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", fontsize=7.6, color=INK2)
    b.set_xticks(x, ETT); b.grid(axis="x", visible=False); b.set_ylabel("Test MSE"); b.set_ylim(0, 0.46)
    b.legend(loc="upper right", ncol=3, fontsize=9)
    title(b, "All ETT datasets")
    title(fig, "Model 2 works, but GPT-2 isn't why", "Removing GPT-2 ties or wins on three of four datasets. Pretraining still beats random weights")
    save(fig, "03_model2_backbones.png", SEED, rect=HEADROOM)


# ---- 4. all methods x all domains
def fig_heatmap():
    rows = [("Shared model (B)", lambda d, k: v("B_gpt2-L6", d, k)),
            ("Prompts, lr 3e-4", lambda d, k: v("Cprompt_B_gpt2-L6_lr3e-4", d, k)),
            ("Prompts, lr 1e-3", lambda d, k: v("Cprompt_B_gpt2-L6", d, k)),
            ("Prompts, lr 3e-3", lambda d, k: v("Cprompt_B_gpt2-L6_lr3e-3", d, k)),
            ("Prompts, 32 tokens", lambda d, k: v("Cprompt_B_gpt2-L6-P32", d, k)),
            ("New heads", lambda d, k: v("Chead_B_gpt2-L6", d, k)),
            ("Separate models, dropout on", lambda d, k: per_domain("A_gpt2-L6-do", d, k)),
            ("Separate models, dropout off", lambda d, k: per_domain("A_gpt2-L6", d, k)),
            ("No LLM, per domain", lambda d, k: per_domain("A_none", d, k)),
            ("DLinear, lr 5e-3", lambda d, k: per_domain("A_dlinear_lr5e-3", d, k))]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.6))
    for ax, key, name in zip(axes, ["test_mse", "test_mae"], ["Test MSE", "Test MAE"]):
        M = np.array([[f(d, key) for d in D] for _, f in rows])
        M = np.c_[M, M.mean(1)]
        pct = (M / M.min(0) - 1) * 100
        im = ax.imshow(pct, cmap=SEQ, vmin=0, vmax=25, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                best = M[i, j] == M[:, j].min()
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9, fontweight="bold" if best else "normal",
                        color="white" if pct[i, j] > 13 else INK)
        ax.set_xticks(range(8), D + ["Mean"]); ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.grid(False); ax.xaxis.tick_top(); ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_xticks(np.arange(-.5, 8), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
        ax.grid(which="minor", color=SURFACE, lw=2); ax.tick_params(which="minor", length=0)
        ax.axvline(6.5, color=SURFACE, lw=5)
        ax.set_ylabel(name, fontweight="semibold", color=INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.012); cb.set_label("% above best in column", fontsize=8.5, color=INK2)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8)
    title(fig, "Every method on every domain", "Darker = further behind the best score in that column. Bold = best in column")
    save(fig, "04_all_methods_all_domains.png", "GPT-2 first 6 layers. Persistence is left out because it would dominate the scale (mean test MSE 0.732); it beats everything on Exchange (0.081). " + SEED, rect=HEADROOM)


# ---- 5. by domain
def fig_domain_gain():
    pr = [(1 - v("Cprompt_B_gpt2-L6_lr3e-3", d) / v("B_gpt2-L6", d)) * 100 for d in D]
    he = [(1 - v("Chead_B_gpt2-L6", d) / v("B_gpt2-L6", d)) * 100 for d in D]
    order = np.argsort(he)[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(7); w = 0.38
    for off, vals, c, lab in [(-w / 2, pr, ORANGE, "New prompts (12k per domain, lr 3e-3)"), (w / 2, he, AQUA, "New heads (3.1M per domain)")]:
        vs = [vals[i] for i in order]
        bars = ax.bar(x + off, vs, w - 0.04, color=c, label=lab)
        for bb, val in zip(bars, vs):
            ax.text(bb.get_x() + bb.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(x, [D[i] for i in order]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Test MSE reduction vs shared model (%)"); ax.legend(loc="upper right")
    title(fig, "Prompts help most where the shared model struggles", "On Exchange, 12k parameters match a 3.1M head. On ETTm1, the head is far ahead")
    save(fig, "05_prompts_vs_heads_by_domain.png", "GPT-2 first 6 layers. Gains are small on ETTh2 and ETTm2, where the shared model is already close to the separate models. " + SEED, rect=HEADROOM)


# ---- 6. cost vs error
def fig_cost():
    pts = [("Prompts, lr 3e-3", 12288, 3.21e6, mean("Cprompt_B_gpt2-L6_lr3e-3"), ORANGE),
           ("Prompts, lr 1e-3", 12288, 3.21e6, mean("Cprompt_B_gpt2-L6"), ORANGE),
           ("Prompts, 32 tokens", 24576, 3.31e6, mean("Cprompt_B_gpt2-L6-P32"), ORANGE),
           ("DLinear", 64704, 7 * 64704, mean_a("A_dlinear_lr5e-3"), BLUE),
           ("No LLM", 3109728, 7 * 3109728, mean_a("A_none"), BLUE),
           ("Separate with GPT-2", 3122016, 7 * 3122016, mean_a("A_gpt2-L6-do"), NEUTRAL),
           ("New heads", 3096672, 3122016 + 7 * 3096672, mean("Chead_B_gpt2-L6"), NEUTRAL)]
    B = mean("B_gpt2-L6")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    off1 = {"Prompts, lr 3e-3": (8, -12), "Prompts, lr 1e-3": (8, 5), "Prompts, 32 tokens": (8, 2), "DLinear": (8, -3), "No LLM": (-8, -13),
            "Separate with GPT-2": (-8, 8), "New heads": (-8, -3)}
    off2 = {"Prompts, lr 3e-3": (9, -3), "Prompts, lr 1e-3": (-8, 6), "Prompts, 32 tokens": (10, 3), "DLinear": (8, -3), "No LLM": (-6, -13),
            "Separate with GPT-2": (-6, 8), "New heads": (8, -4)}
    for ax, idx, offs, xlabel, ttl in [(a, 1, off1, "Parameters added for each new domain (log scale)", "Cost of one more domain"),
                                        (b, 2, off2, "Trainable parameters for all 7 domains (log scale)", "Total cost, all 7 domains")]:
        for p in pts:
            ax.scatter(p[idx], p[3], s=70, color=p[4], edgecolor=SURFACE, lw=1.5, zorder=3)
            dx, dy = offs[p[0]]
            ax.annotate(f"{p[0]}  {p[3]:.3f}", (p[idx], p[3]), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=INK2,
                        ha="left" if dx > 0 else "right", va="center")
        ax.axhline(B, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log"); ax.set_xlabel(xlabel); title(ax, ttl)
    a.text(1.05e4, B + 0.0006, f"Shared model, no adaptation  {B:.3f}", fontsize=9, color=INK2)
    a.set_xlim(7e3, 1.5e7); b.set_xlim(2e5, 1.2e8); a.set_ylim(0.215, 0.241); a.set_ylabel("Mean test MSE over 7 domains")
    title(fig, "Prompts are cheapest per new domain, but not in total", "DLinear reaches lower MSE with 7x fewer total parameters and no LLM")
    save(fig, "06_cost_vs_error.png", "Lower left is better. LLM rows also need the frozen GPT-2 (82M for 6 layers), which isn't counted here. Prompt totals include the shared model. " + SEED, rect=HEADROOM)


# ---- 7. prompt settings
def fig_settings():
    rows = [("16 tokens, lr 3e-4", "Cprompt_B_gpt2-L6_lr3e-4"), ("16 tokens, lr 1e-3", "Cprompt_B_gpt2-L6"),
            ("16 tokens, lr 3e-3", "Cprompt_B_gpt2-L6_lr3e-3"), ("32 tokens, lr 1e-3", "Cprompt_B_gpt2-L6-P32")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, key, name, c in [(axes[0], "test_mse", "Mean test MSE", ORANGE), (axes[1], "val_mse", "Mean validation MSE", ORANGE)]:
        vals = [mean(r, key) for _, r in rows]
        best = int(np.argmin(vals))
        pad = (max(vals) - min(vals)) * 0.45
        for i, val in enumerate(vals):
            ax.plot([min(vals) - pad, val], [i, i], color=GRID, lw=1.2, zorder=1)
            ax.scatter(val, i, s=95, color=c if i == best else NEUTRAL, edgecolor=SURFACE, lw=1.5, zorder=3)
            ax.annotate(f"{val:.4f}", (val, i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK2)
        ax.set_xlim(min(vals) - pad, max(vals) + pad); ax.grid(axis="y", visible=False); ax.set_xlabel(name); title(ax, name)
    axes[0].set_yticks(range(4), [n for n, _ in rows]); axes[0].invert_yaxis()
    title(fig, "Learning rate matters more than prompt length", "A higher rate wins on test and validation, costs no parameters, and sits at the edge of the range tried")
    save(fig, "07_prompt_settings.png", "Dots are compared by position, so the axis doesn't start at zero. The noise level isn't measured. " + SEED, rect=(0, 0.02, 1, 0.86) if False else HEADROOM)


# ---- 8. held out
def fig_heldout():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for ax, d, dlin in zip(axes, ["Weather", "Exchange"], ["A_dlinear_lr5e-3", "A_dlinear_lr5e-3"]):
        rows = [("No adaptation (zero-shot)", v("Z_B_gpt2-L6_ho", d), NEUTRAL),
                ("New prompt, 12k", v("Cprompt_B_gpt2-L6_ho", d), ORANGE),
                ("New head, 3.1M", v("Chead_B_gpt2-L6_ho", d), NEUTRAL),
                ("Separate, dropout on, 3.1M", per_domain("A_gpt2-L6-do", d), NEUTRAL),
                ("Separate, dropout off, 3.1M", per_domain("A_gpt2-L6", d), NEUTRAL),
                ("No LLM, 3.1M", per_domain("A_none", d), NEUTRAL),
                ("DLinear, 65k", per_domain(dlin, d), NEUTRAL),
                ("Persistence, 0", per_domain("A_persistence", d), NEUTRAL)]
        y = np.arange(len(rows))
        ax.barh(y, [r[1] for r in rows], 0.68, color=[r[2] for r in rows])
        top = max(r[1] for r in rows)
        for i, r in enumerate(rows):
            ax.text(r[1] + top * 0.012, i, f"{r[1]:.3f}", va="center", fontsize=9.5, color=INK2)
        ax.set_yticks(y, [r[0] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, top * 1.13); ax.set_xlabel("Test MSE"); title(ax, d)
    title(fig, "On unseen fields, a 12k prompt recovers most of the gap", "It closes 76-78% of the gap on Weather and 60-84% on Exchange, but still trails simple baselines")
    save(fig, "08_heldout_fields.png", "The shared model never saw these fields in training. Prompts used lr 1e-3, not the better 3e-3. DLinear uses lr 5e-3, which validation selects. " + SEED, rect=HEADROOM)


# ---- 9. pretrained vs random
def fig_pretrained():
    st = ["Shared model", "+ new prompts", "+ new heads"]
    pre = [mean("B_gpt2-L6"), mean("Cprompt_B_gpt2-L6"), mean("Chead_B_gpt2-L6")]
    rnd = [mean("B_gpt2-rand-L6"), mean("Cprompt_B_gpt2-rand-L6"), mean("Chead_B_gpt2-rand-L6")]
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    for vals, c, lab in [(pre, BLUE, "Pretrained GPT-2"), (rnd, ORANGE, "Random-init GPT-2")]:
        ax.plot(st, vals, color=c, lw=2, marker="o", ms=8, mec=SURFACE, mew=1.5, label=lab)
    for i in range(3):
        ax.annotate(f"{pre[i]:.3f}", (i, pre[i]), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9.5, color=INK2)
        ax.annotate(f"{rnd[i]:.3f}", (i, rnd[i]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9.5, color=INK2)
    ax.text(0.5, 0.2232, "Pretrained", fontsize=10, color=INK2, ha="center")
    ax.text(0.52, (rnd[0] + rnd[1]) / 2 + 0.006, "Random", fontsize=10, color=INK2)
    ax.set_ylabel("Mean test MSE over 7 domains"); ax.grid(axis="x", visible=False); ax.set_ylim(0.205, 0.305)
    ax.legend(loc="upper right")
    title(fig, "Pretraining helps, and heads can rescue a random backbone", "Prompts cut the error less on the pretrained model (0.010 vs 0.021), but end far lower")
    save(fig, "09_pretrained_vs_random.png", "Random-init shared model early-stopped after 3 of 8 epochs. GPT-2 first 6 layers, prompts at lr 1e-3. " + SEED, rect=HEADROOM)


# ---- 10. dropout
def fig_dropout():
    off = [per_domain("A_gpt2-L6", d) for d in D]; on = [per_domain("A_gpt2-L6-do", d) for d in D]
    pct = [(b - a) / a * 100 for a, b in zip(off, on)]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    y = np.arange(7)
    ax.barh(y, pct, 0.68, color=[BLUE if p < 0 else RED for p in pct])
    for i, p in enumerate(pct):
        ax.text(p + (-0.15 if p < 0 else 0.15), i, f"{p:+.1f}%  ({off[i]:.3f} to {on[i]:.3f})", va="center", ha="right" if p < 0 else "left", fontsize=9, color=INK2)
    ax.set_yticks(y, D); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=1); ax.grid(axis="y", visible=False)
    ax.set_xlim(-9, 16); ax.set_xlabel("Change in test MSE from turning dropout on (%).  Blue = less error, red = more error")
    title(fig, "GPT-2's dropout helps ETT and hurts the other fields", "Separate per-domain models. The mean barely moves: 0.2214 to 0.2203")
    save(fig, "10_dropout_effect.png", SEED, rect=HEADROOM)


# ---- 11-12. LLM ladder
LADDER = [("gpt2-L6", "GPT-2, 6 layers", 82, "GPT-2"), ("gpt2", "GPT-2, 12 layers", 124, "GPT-2"), ("gpt2-medium", "GPT-2 medium", 355, "GPT-2"),
          ("SmolLM2-135M", "SmolLM2-135M", 135, "SmolLM2"), ("SmolLM2-360M", "SmolLM2-360M", 362, "SmolLM2"), ("Qwen2.5-0.5B", "Qwen2.5-0.5B", 494, "Qwen2.5")]
FAM = {"GPT-2": BLUE, "SmolLM2": AQUA, "Qwen2.5": ORANGE}


def fig_ladder():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.9), sharey=True)
    for ax, (pre, name) in zip(axes, [("B_", "Shared model"), ("Cprompt_B_", "+ new prompts"), ("Chead_B_", "+ new heads")]):
        for fam, c in FAM.items():
            pts = sorted((s, mean(f"{pre}{t}-ms_S")) for t, _, s, f in LADDER if f == fam)
            ax.plot(*zip(*pts), color=c, lw=2, marker="o", ms=9, mec=SURFACE, mew=1.5, label=fam, zorder=3)
            sx, sy = pts[-1]
            ax.annotate(f"{sy:.3f}", (sx, sy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
            ax.annotate(f"{pts[0][1]:.3f}" if len(pts) > 1 else "", pts[0], xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
        ax.set_xscale("log"); ax.set_xticks([100, 200, 500], ["100M", "200M", "500M"]); ax.minorticks_off()
        ax.set_xlim(65, 700); ax.set_xlabel("LLM parameters used (log scale)"); title(ax, name)
    axes[0].set_ylabel("Mean test MSE over 7 domains"); axes[0].set_ylim(0.218, 0.28)
    axes[2].legend(loc="upper left", title=None, fontsize=9.5)
    title(fig, "Bigger LLMs didn't lower the error", "Within GPT-2 and SmolLM2, error rises with size. Qwen 0.5B is the largest and the best shared model")
    save(fig, "11_llm_size_vs_error.png", "Light S protocol, so don't compare with rounds 1-2. Large models may be under-trained by it. Nothing at 1B or above was tested. Single seed.", rect=HEADROOM)


def fig_gap():
    fig, ax = plt.subplots(figsize=(9, 4.9))
    off = {"gpt2-L6": (0, 12), "gpt2": (-4, 12), "gpt2-medium": (-8, -13), "SmolLM2-135M": (8, -12), "SmolLM2-360M": (8, 11), "Qwen2.5-0.5B": (-6, 13)}
    for fam, c in FAM.items():
        ax.scatter([], [], color=c, s=75, label=fam)
    for t, lab, s, fam in LADDER:
        b, p, h = mean(f"B_{t}-ms_S"), mean(f"Cprompt_B_{t}-ms_S"), mean(f"Chead_B_{t}-ms_S")
        g = (b - p) / (b - h) * 100
        ax.scatter(s, g, s=95, color=FAM[fam], edgecolor=SURFACE, lw=1.5, zorder=3)
        dx, dy = off[t]
        ax.annotate(f"{lab}  {g:.0f}%", (s, g), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=INK2,
                    ha="left" if dx > 0 else ("right" if dx < -5 else "center"), va="center")
    ax.set_xscale("log"); ax.set_xticks([100, 200, 500], ["100M", "200M", "500M"]); ax.minorticks_off(); ax.set_xlim(60, 800)
    ax.set_ylim(0, 70); ax.set_ylabel("Share of shared-to-head gap closed by prompts (%)"); ax.set_xlabel("LLM parameters used (log scale)")
    ax.legend(loc="lower right")
    title(fig, "Prompts don't catch up with heads as LLMs grow", "The share stays between 41% and 51% across 82M to 494M, with no steady trend")
    save(fig, "12_llm_size_vs_prompt_gap.png", "Light S protocol, prompts at lr 1e-3. Six points and a single seed, so this can't rule out a weak trend or an effect at 1B and above.", rect=HEADROOM)


def fig_llm_domain():
    M = np.array([[(1 - v(f"Cprompt_B_{t}-ms_S", d) / v(f"B_{t}-ms_S", d)) * 100 for d in D] for t, *_ in sorted(LADDER, key=lambda r: r[2])])
    labs = [r[1] for r in sorted(LADDER, key=lambda r: r[2])]
    fig, ax = plt.subplots(figsize=(10, 4.7))
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=9.5, color="white" if abs(M[i, j]) > lim * 0.55 else INK)
    ax.set_xticks(range(7), D); ax.set_yticks(range(6), labs); ax.grid(False); ax.xaxis.tick_top(); ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xticks(np.arange(-.5, 7), minor=True); ax.set_yticks(np.arange(-.5, 6), minor=True); ax.grid(which="minor", color=SURFACE, lw=2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label("Error reduction (%): blue = less error, red = more", fontsize=8.5, color=INK2); cb.outline.set_visible(False)
    title(fig, "Where prompts help, for each LLM", "Test MSE reduction from new prompts vs that LLM's shared model. Exchange, ETTm1 and Electricity gain most")
    save(fig, "13_prompt_gain_by_llm_and_domain.png", "Positive = less error. Light S protocol. 0.0 usually means validation never improved, so the run kept the shared prompt. Negative cells are where validation and test disagree. Single seed.", rect=HEADROOM)


def fig_compute():
    runs = [("GPT-2, 6 layers", "gpt2-L6", 82), ("GPT-2, 12 layers", "gpt2", 124), ("SmolLM2-135M", "SmolLM2-135M", 135),
            ("GPT-2 medium", "gpt2-medium", 355), ("SmolLM2-360M", "SmolLM2-360M", 362), ("Qwen2.5-0.5B", "Qwen2.5-0.5B", 494), ("Qwen2.5-1.5B (stopped)", "Qwen2.5-1.5B", 1500)]
    secs, vram = [], []
    for _, t, _s in runs:
        log = [json.loads(l) for l in open(M3 / f"B_{t}-ms_S" / "log.jsonl")]
        secs.append(min(r["sec"] for r in log) / 60); vram.append(max(r["vram_gb"] for r in log))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    y = np.arange(len(runs))
    colors = [BLUE] * (len(runs) - 1) + [NEUTRAL]
    a.barh(y, secs, 0.68, color=colors); b.barh(y, vram, 0.68, color=colors)
    for i in y:
        a.text(secs[i] + 0.7, i, f"{secs[i]:.0f} min", va="center", fontsize=9.5, color=INK2)
        b.text(vram[i] + 0.06, i, f"{vram[i]:.1f} GB", va="center", fontsize=9.5, color=INK2)
    a.set_yticks(y, [r[0] for r in runs]); a.invert_yaxis()
    for ax in (a, b): ax.grid(axis="y", visible=False)
    a.set_xlim(0, 66); b.set_xlim(0, 6.1); a.set_xlabel("Minutes per shared-model epoch"); b.set_xlabel("Peak GPU memory (GB, card has 6)")
    title(a, "Training time"); title(b, "GPU memory")
    title(fig, "What each LLM costs to train on the RTX 4050", "Qwen2.5-1.5B takes about 2.7x as long per epoch as Qwen 0.5B. Every LLM fits in 6 GB at these settings")
    save(fig, "14_llm_training_cost.png", "Fastest epoch of each run, to exclude sleep. Not all like for like: the two smaller GPT-2 setups ran without gradient checkpointing, which uses more memory. Qwen2.5-1.5B used batch 32 and finished one epoch before the PC restarted.", rect=HEADROOM)


# ---- 15. error by horizon
def fig_horizon():
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    axes = axes.ravel()
    series = [("Shared model", lambda d: M3 / "B_gpt2-L6", BLUE, "-"), ("New prompts (12k)", lambda d: M3 / "Cprompt_B_gpt2-L6_lr3e-3", ORANGE, "-"),
              ("New heads (3.1M)", lambda d: M3 / "Chead_B_gpt2-L6", AQUA, "-"), ("DLinear", lambda d: M3 / f"A_dlinear_lr5e-3_{d}", MUTED, (0, (4, 3)))]
    for ax, d in zip(axes, D):
        for name, path, c, ls in series:
            y = json.load(open(path(d) / "metrics.json"))["results"][d]["mse_per_step"]
            ax.plot(range(1, 97), y, color=c, lw=1.7 if ls == "-" else 1.3, ls=ls, label=name)
        ax.set_xticks([1, 24, 48, 72, 96]); ax.grid(axis="x", visible=False); title(ax, d)
        ax.set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    axes[7].axis("off"); axes[7].legend(h, l, loc="center", fontsize=10.5)
    for i in (0, 4): axes[i].set_ylabel("Test MSE at that step")
    for i in (3, 4, 5, 6): axes[i].set_xlabel("Steps ahead")
    title(fig, "How error grows with forecast distance", "Prompts follow the head closely on some fields and stay near the shared model on others")
    save(fig, "15_error_by_horizon.png", "GPT-2 first 6 layers, prompts at lr 3e-3. Y scales differ by panel, so compare the shape and spacing of lines, not heights across panels. Persistence is left out because of its much larger scale. Single seed.", rect=HEADROOM)


if __name__ == "__main__":
    for f in (fig_generations, fig_effects, fig_model2, fig_heatmap, fig_domain_gain, fig_cost, fig_settings, fig_heldout,
              fig_pretrained, fig_dropout, fig_ladder, fig_gap, fig_llm_domain, fig_compute, fig_horizon):
        f()

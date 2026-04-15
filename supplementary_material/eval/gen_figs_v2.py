#!/usr/bin/env python3
"""Generate all figures for the ECE paper — selective prediction narrative."""
import json, numpy as np
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)
PALETTE = {"vanilla": "#4C72B0", "cot": "#55A868", "search": "#C44E52", "ece": "#8172B2"}

RESULTS_DIR = Path("/home/yangdekun/test/eval/results")
FIGURES_DIR = Path("/home/yangdekun/test/eval/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────
results, metrics = {}, {}
for method in ["vanilla", "cot", "search", "ece"]:
    with open(RESULTS_DIR / f"{method}_results.json") as f:
        results[method] = json.load(f)
    for suffix in ["_metrics.json", "_results_metrics.json"]:
        p = RESULTS_DIR / f"{method}{suffix}"
        if p.exists():
            with open(p) as f:
                metrics[method] = json.load(f)
            break

for method, data in results.items():
    for r in data:
        gold, pred = r["gold_label"], r["pred_verdict"]
        r["is_correct"] = (gold == "true" and pred == "confirmed") or (gold == "false" and pred == "refuted")

methods_order = ["vanilla", "cot", "search", "ece"]
colors = [PALETTE[m] for m in methods_order]

# ═══════════════════════════════════════════════════════════════════════════
# Figure 1: Standard + Selective Accuracy
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (a) Standard accuracy
acc_vals = [metrics[m]["accuracy"] for m in methods_order]
bars = axes[0].bar(methods_order, acc_vals, color=colors)
for bar, val in zip(bars, acc_vals):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f"{val:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold")
axes[0].set_ylim(0, 1.15); axes[0].set_ylabel("Accuracy")
axes[0].set_title("(a) Standard Accuracy")

# (b) Selective: accuracy on certain predictions + coverage
sel_acc, coverage = [], []
for m in methods_order:
    data = results[m]
    n_certain = sum(1 for r in data if r["pred_verdict"] != "uncertain")
    n_correct_certain = sum(1 for r in data if r["is_correct"] and r["pred_verdict"] != "uncertain")
    sel_acc.append(n_correct_certain/n_certain if n_certain else 0)
    coverage.append(n_certain/len(data))

x = np.arange(len(methods_order)); width = 0.35
bars1 = axes[1].bar(x-width/2, sel_acc, width, color=colors, label="Selective Acc.")
bars2 = axes[1].bar(x+width/2, coverage, width, color=colors, alpha=0.4, edgecolor=colors, linewidth=2, label="Coverage")
for bar, val in zip(bars1, sel_acc):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f"{val:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
for bar, val in zip(bars2, coverage):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f"{val:.1%}", ha="center", va="bottom", fontsize=10)
axes[1].set_xticks(x); axes[1].set_xticklabels(methods_order)
axes[1].set_ylim(0, 1.15); axes[1].set_ylabel("Rate")
axes[1].set_title("(b) Selective Prediction: Accuracy vs Coverage")
axes[1].legend(loc="lower right")
plt.tight_layout()
fig.savefig(FIGURES_DIR/"fig1_accuracy_selective.pdf", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR/"fig1_accuracy_selective.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig1_accuracy_selective")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 2: Reliability Diagram (Calibration Curves)
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 5.5))
n_bins = 10
for method, color in PALETTE.items():
    data = results[method]
    confs = np.array([r["pred_confidence"] for r in data])
    corrects = np.array([r["is_correct"] for r in data]).astype(float)
    bin_accs, bin_confs = [], []
    for i in range(n_bins):
        lo, hi = i/n_bins, (i+1)/n_bins
        mask = (confs >= lo) & (confs < hi)
        if mask.any():
            bin_accs.append(corrects[mask].mean())
            bin_confs.append(confs[mask].mean())
    ax.plot(bin_confs, bin_accs, "o-", color=color, label=method.upper(), alpha=0.85, markersize=6)
ax.plot([0,1],[0,1],"k--", alpha=0.3, label="Perfect")
ax.set_xlim(0,1); ax.set_ylim(0,1.05)
ax.set_xlabel("Mean Predicted Confidence"); ax.set_ylabel("Fraction Correct")
ax.set_title("Reliability Diagram"); ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(FIGURES_DIR/"fig2_calibration.pdf", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR/"fig2_calibration.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig2_calibration")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 3: ECE / Brier / AURC comparison
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, key, title in zip(axes, ["ece","brier_score","aurc"],
                           ["ECE (lower=better)","Brier Score (lower=better)","AURC (lower=better)"]):
    vals = [metrics[m][key] for m in methods_order]
    bars = ax.bar(methods_order, vals, color=colors)
    ax.set_title(title)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.02,
                f"{val:.4f}", ha="center", fontsize=10)
plt.tight_layout()
fig.savefig(FIGURES_DIR/"fig3_metrics.pdf", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR/"fig3_metrics.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig3_metrics")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 4: Source Level Analysis (ECE only) — KEY for selective narrative
# ═══════════════════════════════════════════════════════════════════════════
ece_data = results["ece"]
sl_counts = Counter(r.get("source_level","?") for r in ece_data)
sl_order = ["L1","L2","L3","L4"]
sl_colors = ["#1a9850","#91cf60","#fee08b","#fc8d59"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

# (a) Distribution
counts = [sl_counts.get(sl,0) for sl in sl_order]
axes[0].bar(sl_order, counts, color=sl_colors)
axes[0].set_title("(a) Source Level Distribution"); axes[0].set_ylabel("Count")
for i,c in enumerate(counts):
    axes[0].text(i, c+0.5, str(c), ha="center", fontsize=11, fontweight="bold")

# (b) Accuracy by source level
acc_by_sl = {}
for sl in sl_order:
    subset = [r for r in ece_data if r.get("source_level")==sl]
    acc_by_sl[sl] = sum(1 for r in subset if r["is_correct"])/len(subset) if subset else 0
acc_vals_sl = [acc_by_sl[sl] for sl in sl_order]
bars = axes[1].bar(sl_order, acc_vals_sl, color=sl_colors)
axes[1].set_ylim(0,1.15); axes[1].set_title("(b) Accuracy by Source Level"); axes[1].set_ylabel("Accuracy")
for bar,val in zip(bars, acc_vals_sl):
    if val>0:
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                     f"{val:.1%}", ha="center", fontsize=10, fontweight="bold")

# (c) Uncertain rate by source level
unc_by_sl = {}
for sl in sl_order:
    subset = [r for r in ece_data if r.get("source_level")==sl]
    unc_by_sl[sl] = sum(1 for r in subset if r["pred_verdict"]=="uncertain")/len(subset) if subset else 0
unc_vals = [unc_by_sl[sl] for sl in sl_order]
bars = axes[2].bar(sl_order, unc_vals, color=sl_colors)
axes[2].set_ylim(0,1.15); axes[2].set_title("(c) Uncertain Rate by Source Level"); axes[2].set_ylabel("Uncertain Rate")
for bar,val in zip(bars, unc_vals):
    if val>0:
        axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                     f"{val:.1%}", ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
fig.savefig(FIGURES_DIR/"fig4_source_levels.pdf", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR/"fig4_source_levels.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig4_source_levels")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 5: Risk-Coverage Curves
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5.5))
for method, color in PALETTE.items():
    data = results[method]
    confs = np.array([r["pred_confidence"] for r in data])
    corrects = np.array([r["is_correct"] for r in data])
    order = np.argsort(-confs)
    sorted_correct = corrects[order]
    n = len(sorted_correct)
    coverages = np.arange(1, n+1)/n
    risks = np.cumsum(~sorted_correct)/np.arange(1, n+1)
    ax.plot(coverages, risks, color=color, label=method.upper(), linewidth=2)
ax.set_xlabel("Coverage"); ax.set_ylabel("Risk (1-Accuracy)")
ax.set_title("Risk-Coverage Curves"); ax.legend(loc="upper right"); ax.set_xlim(0,1)
plt.tight_layout()
fig.savefig(FIGURES_DIR/"fig5_risk_coverage.pdf", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR/"fig5_risk_coverage.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig5_risk_coverage")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 6: Confidence Distribution (correct vs incorrect)
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, method in zip(axes.flat, methods_order):
    data = results[method]
    correct = [r["pred_confidence"] for r in data if r["is_correct"]]
    incorrect = [r["pred_confidence"] for r in data if not r["is_correct"]]
    if correct: ax.hist(correct, bins=10, range=(0,1), alpha=0.7, color="#55A868", label="Correct", density=True)
    if incorrect: ax.hist(incorrect, bins=10, range=(0,1), alpha=0.7, color="#C44E52", label="Incorrect", density=True)
    ax.set_xlim(0,1); ax.set_title(method.upper()); ax.set_xlabel("Confidence"); ax.set_ylabel("Density"); ax.legend()
plt.suptitle("Confidence Distribution: Correct vs Incorrect", y=1.02, fontsize=14)
plt.tight_layout()
fig.savefig(FIGURES_DIR/"fig6_confidence_dist.pdf", dpi=300, bbox_inches="tight")
fig.savefig(FIGURES_DIR/"fig6_confidence_dist.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig6_confidence_dist")

# ═══════════════════════════════════════════════════════════════════════════
# LaTeX Table
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== Main Results Table (LaTeX) ===")
print(r"\begin{table}[t]")
print(r"\centering\small")
print(r"\caption{Main results on ECE-Bench. ECE method uses selective prediction (6/95 claims deferred). Selective Acc. is accuracy on non-deferred claims.}")
print(r"\label{tab:main_results}")
print(r"\begin{tabular}{lccccccc}")
print(r"\toprule")
print(r"Method & Acc. & Sel.\ Acc. & Coverage & Macro F1 & ECE$\downarrow$ & Brier$\downarrow$ & AURC$\downarrow$ \\")
print(r"\midrule")
for m in methods_order:
    mt = metrics[m]
    data = results[m]
    n_certain = sum(1 for r in data if r["pred_verdict"]!="uncertain")
    n_correct_certain = sum(1 for r in data if r["is_correct"] and r["pred_verdict"]!="uncertain")
    sel = n_correct_certain/n_certain if n_certain else 0
    cov = n_certain/len(data)
    print(f"{m.upper()} & {mt['accuracy']:.1%} & {sel:.1%} & {cov:.1%} & {mt['macro_f1']:.3f} & "
          f"{mt['ece']:.4f} & {mt['brier_score']:.4f} & {mt['aurc']:.4f} \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")

print("\n=== All 6 figures + table generated! ===")

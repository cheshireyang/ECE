#!/usr/bin/env python3
"""
Generate all figures and tables for the ECE paper.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
PALETTE = {"vanilla": "#4C72B0", "cot": "#55A868", "search": "#C44E52", "ece": "#8172B2"}

RESULTS_DIR = Path("/home/yangdekun/test/eval/results")
FIGURES_DIR = Path("/home/yangdekun/test/eval/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    """Load all result files into a single DataFrame."""
    dfs = []
    for method in ["vanilla", "cot", "search", "ece"]:
        path = RESULTS_DIR / f"{method}_results.json"
        if not path.exists():
            print(f"Warning: {path} not found, skipping")
            continue
        with open(path) as f:
            data = json.load(f)
        for r in data:
            # Normalize verdict
            pred = r["pred_verdict"]
            gold = r["gold_label"]
            is_correct = (gold == "true" and pred == "confirmed") or (gold == "false" and pred == "refuted")
            r["is_correct"] = is_correct
            r["abs_confidence_error"] = abs(r["pred_confidence"] - (1.0 if is_correct else 0.0))
        dfs.append(pd.DataFrame(data))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ── Figure 1: Accuracy by Method ────────────────────────────────────────────

def plot_accuracy(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    acc_data = df.groupby("method")["is_correct"].mean().reset_index()
    acc_data = acc_data.sort_values("is_correct", ascending=False)
    order = acc_data["method"].tolist()
    bars = sns.barplot(data=acc_data, x="method", y="is_correct", order=order, palette=PALETTE, ax=ax)
    for bar, val in zip(bars.patches, acc_data["is_correct"].values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Method")
    ax.set_title("Fact-Checking Accuracy by Method")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_accuracy_bar.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig1_accuracy_bar.png", dpi=300)
    plt.close()
    print("Saved fig1_accuracy_bar")


# ── Figure 2: Confidence Calibration ───────────────────────────────────────

def plot_calibration(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    n_bins = 10
    for method, color in PALETTE.items():
        mdf = df[df["method"] == method]
        if mdf.empty:
            continue
        confs = mdf["pred_confidence"].values
        corrects = mdf["is_correct"].values.astype(float)
        bin_accs = []
        bin_confs = []
        for i in range(n_bins):
            lo = i / n_bins
            hi = (i + 1) / n_bins
            mask = (confs >= lo) & (confs < hi)
            if mask.any():
                bin_accs.append(corrects[mask].mean())
                bin_confs.append(confs[mask].mean())
            else:
                bin_accs.append(np.nan)
                bin_confs.append((lo + hi) / 2)
        ax.plot(bin_confs, bin_accs, "o-", color=color, label=method, alpha=0.8)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Fraction of Correct Predictions")
    ax.set_title("Confidence Calibration Curves")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_calibration.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig2_calibration.png", dpi=300)
    plt.close()
    print("Saved fig2_calibration")


# ── Figure 3: Accuracy by Domain ──────────────────────────────────────────

def plot_accuracy_by_domain(df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    acc = df.groupby(["method", "domain"])["is_correct"].mean().reset_index()
    methods_order = ["vanilla", "cot", "search", "ece"]
    sns.barplot(data=acc, x="domain", y="is_correct", hue="method",
                hue_order=methods_order, palette=PALETTE, ax=ax)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Domain")
    ax.set_title("Fact-Checking Accuracy by Domain")
    ax.legend(title="Method", loc="upper right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_accuracy_domain.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig3_accuracy_domain.png", dpi=300)
    plt.close()
    print("Saved fig3_accuracy_domain")


# ── Figure 4: Confidence Distribution ─────────────────────────────────────

def plot_confidence_distribution(df):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, method in zip(axes.flat, ["vanilla", "cot", "search", "ece"]):
        mdf = df[df["method"] == method]
        if mdf.empty:
            ax.set_title(f"{method} (no data)")
            continue
        correct = mdf[mdf["is_correct"]]
        incorrect = mdf[~mdf["is_correct"]]
        if not correct.empty:
            ax.hist(correct["pred_confidence"], bins=10, range=(0, 1),
                    alpha=0.7, color="green", label="Correct", density=True)
        if not incorrect.empty:
            ax.hist(incorrect["pred_confidence"], bins=10, range=(0, 1),
                    alpha=0.7, color="red", label="Incorrect", density=True)
        ax.set_xlim(0, 1)
        ax.set_title(method.upper())
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Density")
        ax.legend()
    plt.suptitle("Confidence Score Distribution (Correct vs Incorrect)", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_confidence_dist.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig4_confidence_dist.png", dpi=300)
    plt.close()
    print("Saved fig4_confidence_dist")


# ── Figure 5: ECE / Brier Score Comparison ─────────────────────────────────

def plot_metric_comparison(df):
    metrics = {}
    for method in ["vanilla", "cot", "search", "ece"]:
        path = RESULTS_DIR / f"{method}_metrics.json"
        if path.exists():
            with open(path) as f:
                metrics[method] = json.load(f)

    if not metrics:
        print("No metrics files found")
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    methods = list(metrics.keys())
    colors = [PALETTE[m] for m in methods]

    # ECE
    ece_vals = [metrics[m]["ece"] for m in methods]
    axes[0].bar(methods, ece_vals, color=colors)
    axes[0].set_title("Expected Calibration Error (↓)")
    axes[0].set_ylabel("ECE")
    for i, v in enumerate(ece_vals):
        axes[0].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)

    # Brier Score
    brier_vals = [metrics[m]["brier_score"] for m in methods]
    axes[1].bar(methods, brier_vals, color=colors)
    axes[1].set_title("Brier Score (↓)")
    axes[1].set_ylabel("Brier Score")
    for i, v in enumerate(brier_vals):
        axes[1].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=10)

    # AURC
    aurc_vals = [metrics[m]["aurc"] for m in methods]
    axes[2].bar(methods, aurc_vals, color=colors)
    axes[2].set_title("Area Under Risk-Coverage (↓)")
    axes[2].set_ylabel("AURC")
    for i, v in enumerate(aurc_vals):
        axes[2].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_metrics_comparison.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig5_metrics_comparison.png", dpi=300)
    plt.close()
    print("Saved fig5_metrics_comparison")


# ── Figure 6: Source Level Distribution (ECE only) ─────────────────────────

def plot_source_levels(df):
    ece_df = df[df["method"] == "ece"]
    if ece_df.empty:
        print("No ECE results, skipping source level plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Overall distribution
    sl_counts = ece_df["source_level"].value_counts().sort_index()
    colors_sl = {"L1": "#1a9850", "L2": "#91cf60", "L3": "#d9ef8b",
                 "L4": "#fee08b", "L5": "#fc8d59"}
    sl_colors = [colors_sl.get(sl, "#999") for sl in sl_counts.index]
    axes[0].bar(sl_counts.index, sl_counts.values, color=sl_colors)
    axes[0].set_title("Source Level Distribution")
    axes[0].set_xlabel("Source Level")
    axes[0].set_ylabel("Count")

    # Accuracy by source level
    acc_by_sl = ece_df.groupby("source_level")["is_correct"].mean()
    sl_colors2 = [colors_sl.get(sl, "#999") for sl in acc_by_sl.index]
    axes[1].bar(acc_by_sl.index, acc_by_sl.values, color=sl_colors2)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Accuracy by Source Level")
    axes[1].set_xlabel("Source Level")
    axes[1].set_ylabel("Accuracy")
    for i, (sl, val) in enumerate(acc_by_sl.items()):
        axes[1].text(i, val + 0.02, f"{val:.1%}", ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_source_levels.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig6_source_levels.png", dpi=300)
    plt.close()
    print("Saved fig6_source_levels")


# ── Figure 7: Accuracy by Difficulty ───────────────────────────────────────

def plot_accuracy_by_difficulty(df):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    methods_order = ["vanilla", "cot", "search", "ece"]
    diff_order = ["easy", "medium", "hard"]
    acc = df.groupby(["method", "difficulty"])["is_correct"].mean().reset_index()
    sns.barplot(data=acc, x="difficulty", y="is_correct", hue="method",
                order=diff_order, hue_order=methods_order, palette=PALETTE, ax=ax)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Difficulty")
    ax.set_title("Fact-Checking Accuracy by Claim Difficulty")
    ax.legend(title="Method")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_accuracy_difficulty.pdf", dpi=300)
    fig.savefig(FIGURES_DIR / "fig7_accuracy_difficulty.png", dpi=300)
    plt.close()
    print("Saved fig7_accuracy_difficulty")


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_results()
    if df.empty:
        print("No results found. Run experiments first.")
        exit(1)
    print(f"Loaded {len(df)} results across {df['method'].nunique()} methods")

    plot_accuracy(df)
    plot_calibration(df)
    plot_accuracy_by_domain(df)
    plot_confidence_distribution(df)
    plot_metric_comparison(df)
    plot_source_levels(df)
    plot_accuracy_by_difficulty(df)

    # Print summary table for LaTeX
    print("\n\n=== LaTeX Table ===")
    metrics_all = {}
    for method in ["vanilla", "cot", "search", "ece"]:
        path = RESULTS_DIR / f"{method}_metrics.json"
        if path.exists():
            with open(path) as f:
                metrics_all[method] = json.load(f)

    if metrics_all:
        print(r"\begin{table}[t]")
        print(r"\centering")
        print(r"\small")
        print(r"\caption{Main results on the ECE-Bench fact-checking benchmark. Arrows indicate direction of better performance.}")
        print(r"\label{tab:main_results}")
        print(r"\begin{tabular}{lcccccc}")
        print(r"\toprule")
        print(r"Method & Accuracy & Macro F1 & ECE $\downarrow$ & Brier $\downarrow$ & AURC $\downarrow$ \\")
        print(r"\midrule")
        for method in ["vanilla", "cot", "search", "ece"]:
            m = metrics_all[method]
            print(f"{method.upper()} & {m['accuracy']:.1%} & {m['macro_f1']:.3f} & "
                  f"{m['ece']:.3f} & {m['brier_score']:.3f} & {m['aurc']:.3f} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")

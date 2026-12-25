"""Automated Exploratory Data Analysis (EDA) & publication-quality visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for reliable CLI/CI rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR, REPORTS_DIR
from .loader import LoadedDataset

# FinGuard AI chart styling (clean fintech aesthetic)
COLORS = {
    "legit": "#3B82F6",
    "fraud": "#EF4444",
    "accent": "#14B8A6",
    "bg": "#0F172A",
    "surface": "#11161D",
    "grid": "#232C38",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}


def _apply_theme() -> None:
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor": COLORS["surface"],
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "text.color": COLORS["text"],
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.55,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def _source_subtitle(source: str) -> str:
    label_map = {
        "paysim_public": "Source: PaySim Public Dataset",
        "creditcard_public": "Source: Credit Card Fraud Public Dataset",
        "synthetic_demo": "Source: Synthetic Demo Dataset (PaySim Schema — Not Real Benchmark)",
    }
    return label_map.get(source, f"Source: {source}")


def run_eda(
    loaded: LoadedDataset,
    engineered_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Compute real EDA metrics and generate 5 diagnostic PNG figures."""
    _apply_theme()
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = loaded.df
    target = loaded.target_col
    subtitle = _source_subtitle(loaded.source)

    n_rows, n_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    dup_count = int(df.duplicated().sum())
    fraud_count = int((df[target] == 1).sum())
    legit_count = int((df[target] == 0).sum())
    fraud_rate = float(fraud_count / max(n_rows, 1))
    imbalance_ratio = float(legit_count / max(fraud_count, 1))

    amount_col = "amount" if loaded.kind == "paysim" else "Amount"

    # --- Summary Dictionary (exact measured statistics) ---
    summary: dict[str, Any] = {
        "data_source": loaded.source,
        "dataset_kind": loaded.kind,
        "row_count": n_rows,
        "raw_column_count": n_cols,
        "engineered_column_count": int(engineered_df.shape[1]),
        "missing_values_total": missing_total,
        "duplicate_rows": dup_count,
        "legit_count": legit_count,
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_rate, 6),
        "imbalance_ratio_legit_to_fraud": round(imbalance_ratio, 2),
        "amount_stats": {
            "legit_median": round(float(df.loc[df[target] == 0, amount_col].median()), 2),
            "fraud_median": round(float(df.loc[df[target] == 1, amount_col].median()), 2),
            "legit_p95": round(float(df.loc[df[target] == 0, amount_col].quantile(0.95)), 2),
            "fraud_p95": round(float(df.loc[df[target] == 1, amount_col].quantile(0.95)), 2),
            "max_amount": round(float(df[amount_col].max()), 2),
        },
        "figures": [],
    }

    # --- Figure 1: Class Imbalance ---
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    counts = [legit_count, fraud_count]
    bars = ax.bar(["Legitimate (0)", "Fraud (1)"], counts, color=[COLORS["legit"], COLORS["fraud"]], width=0.52)
    ax.set_yscale("log")
    ax.set_ylabel("Transaction Count (log scale)")
    ax.set_title(f"Class Imbalance ({fraud_rate * 100:.2f}% Fraud | 1:{imbalance_ratio:.1f})", pad=18)
    fig.text(0.5, 0.90, subtitle, ha="center", color=COLORS["muted"], fontsize=8.5)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count * 1.15,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontweight="bold",
            color=COLORS["text"],
        )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig1 = figures_dir / "01_class_imbalance.png"
    fig.savefig(fig1, dpi=150)
    plt.close(fig)
    summary["figures"].append(str(fig1.relative_to(reports_dir.parent)).replace("\\", "/"))

    # --- Figure 2: Fraud Rate by Transaction Type (PaySim) or PCA Top Correlations (CreditCard) ---
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    if loaded.kind == "paysim":
        type_stats = (
            df.groupby("type")[target]
            .agg(total="count", fraud_sum="sum", fraud_rate="mean")
            .sort_values("fraud_rate", ascending=False)
        )
        summary["fraud_by_type"] = {
            t: {
                "total": int(r["total"]),
                "fraud_count": int(r["fraud_sum"]),
                "fraud_rate": round(float(r["fraud_rate"]), 6),
            }
            for t, r in type_stats.iterrows()
        }
        bar_colors = [COLORS["fraud"] if r > 0 else COLORS["muted"] for r in type_stats["fraud_rate"]]
        bars = ax.bar(type_stats.index, type_stats["fraud_rate"] * 100, color=bar_colors, width=0.58)
        ax.set_ylabel("Fraud Rate (%)")
        ax.set_title("Fraud Rate by Transaction Type", pad=18)
        for bar, (_, r) in zip(bars, type_stats.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{r['fraud_rate'] * 100:.2f}%\n(n={int(r['fraud_sum'])})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=COLORS["text"],
            )
    else:
        num_corr = df.corr(numeric_only=True)[target].drop(target).abs().sort_values(ascending=False).head(10)
        summary["top_target_correlations"] = {k: round(float(v), 4) for k, v in num_corr.items()}
        ax.barh(num_corr.index[::-1], num_corr.values[::-1], color=COLORS["accent"])
        ax.set_xlabel("|Pearson Correlation with Class|")
        ax.set_title("Top 10 Features Correlated with Fraud", pad=18)
    fig.text(0.5, 0.90, subtitle, ha="center", color=COLORS["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig2 = figures_dir / "02_fraud_by_type.png"
    fig.savefig(fig2, dpi=150)
    plt.close(fig)
    summary["figures"].append(str(fig2.relative_to(reports_dir.parent)).replace("\\", "/"))

    # --- Figure 3: Log Amount Distribution (Fraud vs Legitimate) ---
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    legit_log = np.log1p(np.maximum(0.0, df.loc[df[target] == 0, amount_col]))
    fraud_log = np.log1p(np.maximum(0.0, df.loc[df[target] == 1, amount_col]))
    ax.hist(legit_log, bins=50, density=True, alpha=0.55, color=COLORS["legit"], label="Legitimate")
    ax.hist(fraud_log, bins=40, density=True, alpha=0.65, color=COLORS["fraud"], label="Fraud")
    ax.set_xlabel("log(1 + Transaction Amount)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction Amount Distribution (Log Scale)", pad=18)
    ax.legend(frameon=False)
    fig.text(0.5, 0.90, subtitle, ha="center", color=COLORS["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig3 = figures_dir / "03_amount_distribution.png"
    fig.savefig(fig3, dpi=150)
    plt.close(fig)
    summary["figures"].append(str(fig3.relative_to(reports_dir.parent)).replace("\\", "/"))

    # --- Figure 4: Hourly Fraud Rate Pattern ---
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    hourly = engineered_df.groupby("hour_of_day")[target].agg(count="count", fraud_rate="mean")
    ax.plot(hourly.index, hourly["fraud_rate"] * 100, color=COLORS["fraud"], linewidth=2.2, marker="o", markersize=4.5)
    ax.fill_between(hourly.index, hourly["fraud_rate"] * 100, alpha=0.18, color=COLORS["fraud"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Fraud Rate (%)")
    ax.set_title("Temporal Fraud Rate by Hour of Day", pad=18)
    fig.text(0.5, 0.90, subtitle, ha="center", color=COLORS["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig4 = figures_dir / "04_hourly_fraud_pattern.png"
    fig.savefig(fig4, dpi=150)
    plt.close(fig)
    summary["figures"].append(str(fig4.relative_to(reports_dir.parent)).replace("\\", "/"))

    # --- Figure 5: Correlation Heatmap of Key Engineered Features ---
    numeric_cols = engineered_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 14:
        top_cols = (
            engineered_df[numeric_cols]
            .corr()[target]
            .abs()
            .sort_values(ascending=False)
            .head(12)
            .index.tolist()
        )
    else:
        top_cols = numeric_cols

    corr = engineered_df[top_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.4,
        linecolor=COLORS["grid"],
        cbar_kws={"shrink": 0.78},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Top Numerical Features vs Target)", pad=18)
    fig.text(0.5, 0.94, subtitle, ha="center", color=COLORS["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig5 = figures_dir / "05_correlation_heatmap.png"
    fig.savefig(fig5, dpi=150)
    plt.close(fig)
    summary["figures"].append(str(fig5.relative_to(reports_dir.parent)).replace("\\", "/"))

    # Save JSON summary
    summary_path = reports_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary

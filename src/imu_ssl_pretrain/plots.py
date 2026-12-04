"""Plotting helpers for few-shot curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROTOCOL_STYLE = {
    "scratch": {"label": "Supervised from scratch", "color": "#4C78A8", "ls": "--"},
    "linear_probe": {"label": "Linear probe (frozen SSL)", "color": "#F58518", "ls": "-"},
    "finetune": {"label": "Fine-tune pretrained", "color": "#54A24B", "ls": "-"},
}


def plot_fewshot_curves(summary: pd.DataFrame, path: Path | str) -> Path:
    """Plot macro-F1 vs k for each protocol."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    for protocol, style in PROTOCOL_STYLE.items():
        sub = summary[summary["protocol"] == protocol].sort_values("k")
        if sub.empty:
            continue
        ax.errorbar(
            sub["k"],
            sub["macro_f1_mean"],
            yerr=sub["macro_f1_std"].fillna(0.0),
            marker="o",
            linewidth=2,
            linestyle=style["ls"],
            color=style["color"],
            label=style["label"],
            capsize=3,
        )
    ax.set_xlabel("Labelled shots per class (k)")
    ax.set_ylabel("Macro-F1 (subject-independent test)")
    ax.set_title("Few-shot HAR on synthetic-demo IMU windows")
    ax.set_xticks(sorted(summary["k"].unique()))
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path

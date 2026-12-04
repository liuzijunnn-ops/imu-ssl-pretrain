"""Few-shot evaluation across protocols and labelled-shot budgets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from imu_ssl_pretrain.encoder import IMUEncoder
from imu_ssl_pretrain.fewshot import (
    Protocol,
    clone_encoder,
    evaluate_split,
    make_kshot_indices,
    train_classifier,
)
from imu_ssl_pretrain.pretrain import pretrain_encoder
from imu_ssl_pretrain.synthetic import ACTIVITY_NAMES, SyntheticConfig, default_subject_split, generate_synthetic_dataset


PROTOCOLS: tuple[Protocol, ...] = ("scratch", "linear_probe", "finetune")


def run_fewshot_grid(
    windows: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    encoder: IMUEncoder,
    ks: Sequence[int] = (1, 5, 10),
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 40,
    n_classes: int | None = None,
) -> pd.DataFrame:
    """Evaluate scratch / linear probe / fine-tune over k and seeds."""
    if n_classes is None:
        n_classes = int(labels.max()) + 1
    test_idx = np.flatnonzero(test_mask)
    rows: list[dict[str, float | int | str]] = []

    for k in ks:
        for seed in seeds:
            train_idx = make_kshot_indices(
                labels,
                train_mask,
                k=k,
                seed=int(seed),
                n_classes=n_classes,
            )
            for protocol in PROTOCOLS:
                enc = clone_encoder(encoder)
                model = train_classifier(
                    enc,
                    windows,
                    labels,
                    train_idx,
                    protocol=protocol,
                    n_classes=n_classes,
                    epochs=epochs,
                    seed=int(seed) + 17 * k,
                )
                metrics = evaluate_split(model, windows, labels, test_idx)
                rows.append(
                    {
                        "k": int(k),
                        "seed": int(seed),
                        "protocol": protocol,
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "n_train": int(train_idx.size),
                        "n_test": int(test_idx.size),
                    }
                )
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over seeds for each (k, protocol)."""
    grouped = (
        results.groupby(["k", "protocol"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_seeds=("seed", "nunique"),
        )
        .sort_values(["k", "protocol"])
        .reset_index(drop=True)
    )
    return grouped


def run_demo_pipeline(
    *,
    output_dir: Path | str = Path("results"),
    figure_dir: Path | str = Path("figures"),
    epochs_pretrain: int = 20,
    epochs_down: int = 35,
    ks: Sequence[int] = (1, 5, 10),
    seeds: Sequence[int] = (0, 1, 2),
    config: SyntheticConfig | None = None,
) -> dict[str, Path]:
    """Generate synthetic-demo data, pretrain, evaluate, write tables and a figure."""
    from imu_ssl_pretrain.plots import plot_fewshot_curves

    output_dir = Path(output_dir)
    figure_dir = Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    cfg = config or SyntheticConfig()
    data = generate_synthetic_dataset(cfg)
    windows = data["windows"]  # type: ignore[assignment]
    labels = data["labels"]  # type: ignore[assignment]
    subject_ids = data["subject_ids"]  # type: ignore[assignment]
    assert isinstance(windows, np.ndarray)
    assert isinstance(labels, np.ndarray)
    assert isinstance(subject_ids, np.ndarray)

    train_mask, test_mask = default_subject_split(subject_ids, n_test_subjects=2, seed=cfg.seed)
    pretrain_windows = windows[train_mask]

    contrastive = pretrain_encoder(
        pretrain_windows,
        epochs=epochs_pretrain,
        batch_size=64,
        seed=cfg.seed,
    )
    encoder = contrastive.encoder

    results = run_fewshot_grid(
        windows,
        labels,
        train_mask,
        test_mask,
        encoder=encoder,
        ks=ks,
        seeds=seeds,
        epochs=epochs_down,
        n_classes=len(ACTIVITY_NAMES),
    )
    summary = summarise(results)

    folds_path = output_dir / "fewshot_folds.csv"
    summary_path = output_dir / "fewshot_summary.csv"
    md_path = output_dir / "summary.md"
    results.to_csv(folds_path, index=False)
    summary.to_csv(summary_path, index=False)

    fig_path = figure_dir / "fewshot_curves.png"
    plot_fewshot_curves(summary, fig_path)

    lines = [
        "# imu-ssl-pretrain demo summary",
        "",
        f"Source: **synthetic-demo** (seed={cfg.seed}).",
        f"Subjects: {cfg.n_subjects} (2 held out for subject-independent test).",
        f"Windows: {windows.shape[0]} × length {windows.shape[1]} × {windows.shape[2]} channels.",
        f"Classes: {', '.join(ACTIVITY_NAMES)}.",
        f"Pretrain epochs: {epochs_pretrain}; downstream epochs: {epochs_down}; seeds: {list(seeds)}.",
        "",
        "## Macro-F1 by labelled shots (mean over seeds)",
        "",
        "| k | scratch | linear_probe | finetune |",
        "|--:|--------:|-------------:|---------:|",
    ]
    for k in ks:
        vals = {}
        for protocol in PROTOCOLS:
            row = summary[(summary["k"] == k) & (summary["protocol"] == protocol)]
            if len(row):
                vals[protocol] = float(row["macro_f1_mean"].iloc[0])
            else:
                vals[protocol] = float("nan")
        lines.append(
            f"| {k} | {vals['scratch']:.3f} | {vals['linear_probe']:.3f} | {vals['finetune']:.3f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "folds": folds_path,
        "summary": summary_path,
        "markdown": md_path,
        "figure": fig_path,
    }

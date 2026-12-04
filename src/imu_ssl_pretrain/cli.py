"""Command-line interface: demo, pretrain, fewshot / evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from imu_ssl_pretrain import __version__
from imu_ssl_pretrain.data import ensure_synthetic_demo, load_dataset, save_dataset
from imu_ssl_pretrain.pretrain import load_encoder, pretrain_encoder, save_encoder
from imu_ssl_pretrain.synthetic import SyntheticConfig, default_subject_split, generate_synthetic_dataset


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _add_fewshot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, default=None, help="NPZ corpus. Default: bundled synthetic-demo.")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/encoder.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--figure-dir", type=Path, default=Path("figures"))
    parser.add_argument("--shots", type=str, default="1,5,10", help="Comma-separated k-shot values.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of few-shot seeds.")
    parser.add_argument("--epochs", type=int, default=40, help="Downstream training epochs.")
    parser.add_argument("--seed", type=int, default=2026)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="imu-ssl-pretrain",
        description=(
            "Self-supervised contrastive pretraining for wearable IMU windows, "
            "with few-shot activity recognition evaluation."
        ),
    )
    parser.add_argument("--version", action="version", version=f"imu-ssl-pretrain {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Generate synthetic-demo data, pretrain, run few-shot evaluation, write tables/figure.",
    )
    p_demo.add_argument("--output-dir", type=Path, default=Path("results"))
    p_demo.add_argument("--figure-dir", type=Path, default=Path("figures"))
    p_demo.add_argument("--epochs", type=int, default=20, help="Contrastive pretrain epochs (default: 20).")
    p_demo.add_argument("--down-epochs", type=int, default=35, help="Downstream train epochs (default: 35).")
    p_demo.add_argument("--shots", type=str, default="1,5,10", help="Comma-separated k-shot values.")
    p_demo.add_argument("--seeds", type=int, default=3, help="Number of few-shot seeds (default: 3).")
    p_demo.add_argument("--seed", type=int, default=2026, help="Synthetic data / pretrain seed.")

    p_gen = sub.add_parser("generate-demo-data", help="Write the bundled synthetic-demo npz.")
    p_gen.add_argument("--out", type=Path, default=Path("data/synthetic_demo.npz"))
    p_gen.add_argument("--seed", type=int, default=2026)

    p_pre = sub.add_parser("pretrain", help="Contrastive pretrain on a windowed npz (or synthetic-demo).")
    p_pre.add_argument("--data", type=Path, default=None, help="NPZ with windows[, subject_ids]. Default: synthetic-demo.")
    p_pre.add_argument("--checkpoint", type=Path, default=Path("results/encoder.pt"))
    p_pre.add_argument("--epochs", type=int, default=20)
    p_pre.add_argument("--batch-size", type=int, default=64)
    p_pre.add_argument("--seed", type=int, default=2026)
    p_pre.add_argument(
        "--all-subjects",
        action="store_true",
        help="Pretrain on all subjects in the npz (default: train subjects only).",
    )

    p_fs = sub.add_parser("fewshot", help="Few-shot evaluation with scratch / linear probe / fine-tune.")
    _add_fewshot_args(p_fs)

    p_ev = sub.add_parser("evaluate", help="Alias for fewshot.")
    _add_fewshot_args(p_ev)

    args = parser.parse_args(argv)

    if args.command == "generate-demo-data":
        data = generate_synthetic_dataset(SyntheticConfig(seed=args.seed))
        path = save_dataset(args.out, data)
        print(f"Wrote synthetic-demo corpus to {path} ({data['windows'].shape[0]} windows)")
        return 0

    if args.command == "demo":
        from imu_ssl_pretrain.evaluate import run_demo_pipeline

        ensure_synthetic_demo(config=SyntheticConfig(seed=args.seed))
        paths = run_demo_pipeline(
            output_dir=args.output_dir,
            figure_dir=args.figure_dir,
            epochs_pretrain=args.epochs,
            epochs_down=args.down_epochs,
            ks=_parse_int_list(args.shots),
            seeds=list(range(args.seeds)),
            config=SyntheticConfig(seed=args.seed),
        )
        print("Demo complete (synthetic-demo).")
        for key, path in paths.items():
            print(f"  {key}: {path}")
        return 0

    if args.command == "pretrain":
        if args.data is None:
            data_path = ensure_synthetic_demo()
            data = load_dataset(data_path)
        else:
            data = load_dataset(args.data)
        windows = data["windows"]
        if not args.all_subjects and "subject_ids" in data:
            train_mask, _ = default_subject_split(data["subject_ids"], seed=args.seed)
            windows = windows[train_mask]
        model = pretrain_encoder(
            windows,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        path = save_encoder(model, args.checkpoint)
        meta = {
            "n_windows": int(windows.shape[0]),
            "epochs": args.epochs,
            "seed": args.seed,
            "n_params": int(getattr(model, "n_params", 0)),
            "final_loss": float(model.history[-1]) if getattr(model, "history", None) else None,
            "source": data.get("source", "unknown"),
        }
        print(json.dumps(meta, indent=2))
        print(f"Saved encoder to {path}")
        return 0

    if args.command in {"fewshot", "evaluate"}:
        from imu_ssl_pretrain.evaluate import run_fewshot_grid, summarise
        from imu_ssl_pretrain.plots import plot_fewshot_curves

        if args.data is None:
            data_path = ensure_synthetic_demo()
            data = load_dataset(data_path)
        else:
            data = load_dataset(args.data)
        windows = data["windows"]
        labels = data["labels"]
        subject_ids = data["subject_ids"]
        train_mask, test_mask = default_subject_split(subject_ids, seed=args.seed)

        if Path(args.checkpoint).exists():
            encoder = load_encoder(args.checkpoint)
        else:
            model = pretrain_encoder(windows[train_mask], epochs=15, seed=args.seed)
            encoder = model.encoder
            save_encoder(model, args.checkpoint)

        results = run_fewshot_grid(
            windows,
            labels,
            train_mask,
            test_mask,
            encoder=encoder,
            ks=_parse_int_list(args.shots),
            seeds=list(range(args.seeds)),
            epochs=args.epochs,
            n_classes=len(data["activity_names"]),
        )
        summary = summarise(results)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        folds = args.output_dir / "fewshot_folds.csv"
        summary_path = args.output_dir / "fewshot_summary.csv"
        results.to_csv(folds, index=False)
        summary.to_csv(summary_path, index=False)
        fig = plot_fewshot_curves(summary, args.figure_dir / "fewshot_curves.png")
        print(summary.to_string(index=False))
        print(f"Wrote {folds}")
        print(f"Wrote {summary_path}")
        print(f"Wrote {fig}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

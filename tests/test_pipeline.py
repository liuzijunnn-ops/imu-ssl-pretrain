from __future__ import annotations

from pathlib import Path

from imu_ssl_pretrain.encoder import IMUEncoder, n_parameters
from imu_ssl_pretrain.evaluate import run_fewshot_grid, summarise
from imu_ssl_pretrain.pretrain import load_encoder, pretrain_encoder, save_encoder
from imu_ssl_pretrain.synthetic import SyntheticConfig, default_subject_split, generate_synthetic_dataset


def test_short_pretrain_and_fewshot(tmp_path: Path) -> None:
    cfg = SyntheticConfig(n_subjects=4, windows_per_class=12, window_length=48, seed=7)
    data = generate_synthetic_dataset(cfg)
    windows = data["windows"]
    labels = data["labels"]
    train_mask, test_mask = default_subject_split(data["subject_ids"], n_test_subjects=1)

    model = pretrain_encoder(windows[train_mask], epochs=3, batch_size=16, seed=7)
    assert n_parameters(model) > 1000
    assert len(model.history) == 3

    ckpt = tmp_path / "enc.pt"
    save_encoder(model, ckpt)
    enc = load_encoder(ckpt)
    assert isinstance(enc, IMUEncoder)

    results = run_fewshot_grid(
        windows,
        labels,
        train_mask,
        test_mask,
        encoder=enc,
        ks=(1, 5),
        seeds=(0, 1),
        epochs=8,
        n_classes=6,
    )
    assert set(results["protocol"]) == {"scratch", "linear_probe", "finetune"}
    summary = summarise(results)
    assert not summary.empty
    assert float(results["macro_f1"].mean()) > 0.20


def test_pretrained_helps_at_one_shot() -> None:
    """On the designed synthetic corpus, fine-tune should beat scratch at k=1 (mean of seeds)."""
    cfg = SyntheticConfig(n_subjects=8, windows_per_class=40, window_length=64, seed=2026)
    data = generate_synthetic_dataset(cfg)
    windows = data["windows"]
    labels = data["labels"]
    train_mask, test_mask = default_subject_split(data["subject_ids"], n_test_subjects=2)

    model = pretrain_encoder(windows[train_mask], epochs=20, batch_size=64, seed=2026)
    results = run_fewshot_grid(
        windows,
        labels,
        train_mask,
        test_mask,
        encoder=model.encoder,
        ks=(1,),
        seeds=(0, 1, 2),
        epochs=40,
        n_classes=6,
    )
    summary = summarise(results)
    scratch = float(summary.loc[summary["protocol"] == "scratch", "macro_f1_mean"].iloc[0])
    finetune = float(summary.loc[summary["protocol"] == "finetune", "macro_f1_mean"].iloc[0])
    assert finetune >= scratch - 1e-6
    assert finetune > 0.55

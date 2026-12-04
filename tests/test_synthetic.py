from __future__ import annotations

import numpy as np

from imu_ssl_pretrain.synthetic import (
    ACTIVITY_NAMES,
    SyntheticConfig,
    default_subject_split,
    generate_synthetic_dataset,
)


def test_synthetic_deterministic() -> None:
    cfg = SyntheticConfig(n_subjects=3, windows_per_class=5, seed=123)
    a = generate_synthetic_dataset(cfg)
    b = generate_synthetic_dataset(cfg)
    assert np.allclose(a["windows"], b["windows"])
    assert np.array_equal(a["labels"], b["labels"])
    assert a["source"] == "synthetic-demo"


def test_synthetic_shapes_and_balance() -> None:
    cfg = SyntheticConfig(n_subjects=4, windows_per_class=7, seed=0)
    data = generate_synthetic_dataset(cfg)
    n = 4 * len(ACTIVITY_NAMES) * 7
    assert data["windows"].shape == (n, 64, 6)
    assert data["labels"].shape == (n,)
    counts = np.bincount(data["labels"], minlength=len(ACTIVITY_NAMES))
    assert np.all(counts == 4 * 7)


def test_subject_split() -> None:
    cfg = SyntheticConfig(n_subjects=5, windows_per_class=2, seed=1)
    data = generate_synthetic_dataset(cfg)
    train, test = default_subject_split(data["subject_ids"], n_test_subjects=2)
    assert train.sum() + test.sum() == data["labels"].size
    assert set(data["subject_ids"][test].tolist()) == {3, 4}

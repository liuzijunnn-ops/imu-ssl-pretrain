from __future__ import annotations

import numpy as np

from imu_ssl_pretrain.fewshot import make_kshot_indices
from imu_ssl_pretrain.synthetic import SyntheticConfig, default_subject_split, generate_synthetic_dataset


def test_kshot_counts() -> None:
    data = generate_synthetic_dataset(SyntheticConfig(n_subjects=4, windows_per_class=10, seed=2))
    train, _ = default_subject_split(data["subject_ids"], n_test_subjects=1)
    idx = make_kshot_indices(data["labels"], train, k=3, seed=0, n_classes=6)
    assert idx.size == 18
    assert len(set(idx.tolist())) == 18
    for c in range(6):
        assert int((data["labels"][idx] == c).sum()) == 3

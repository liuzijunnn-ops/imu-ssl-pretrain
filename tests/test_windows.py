from __future__ import annotations

import numpy as np

from imu_ssl_pretrain.windows import to_channel_first, zscore_windows


def test_zscore_per_window() -> None:
    x = np.random.default_rng(0).normal(size=(5, 40, 6)).astype(np.float32) * 3 + 10
    z = zscore_windows(x)
    means = z.mean(axis=1)
    stds = z.std(axis=1)
    assert np.allclose(means, 0.0, atol=1e-5)
    assert np.allclose(stds, 1.0, atol=1e-4)


def test_channel_first() -> None:
    x = np.zeros((2, 10, 6), dtype=np.float32)
    y = to_channel_first(x)
    assert y.shape == (2, 6, 10)

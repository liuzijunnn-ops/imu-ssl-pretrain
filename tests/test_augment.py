from __future__ import annotations

import numpy as np

from imu_ssl_pretrain.augment import (
    add_gaussian_noise,
    amplitude_scale,
    augment_view,
    axis_rotation_2d,
    channel_dropout,
    time_crop_resize,
    time_mask,
    two_views,
)


def test_augmentations_preserve_shape() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 64, 6)).astype(np.float32)
    assert add_gaussian_noise(x, rng).shape == x.shape
    assert amplitude_scale(x, rng).shape == x.shape
    assert time_crop_resize(x, rng).shape == x.shape
    assert channel_dropout(x, rng).shape == x.shape
    assert axis_rotation_2d(x, rng).shape == x.shape
    assert time_mask(x, rng).shape == x.shape
    assert augment_view(x, rng).shape == x.shape
    v1, v2 = two_views(x, rng)
    assert v1.shape == x.shape and v2.shape == x.shape


def test_single_window_augment() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(64, 6)).astype(np.float32)
    y = augment_view(x, rng)
    assert y.shape == (64, 6)


def test_channel_dropout_keeps_one_channel() -> None:
    rng = np.random.default_rng(2)
    x = np.ones((4, 32, 6), dtype=np.float32)
    y = channel_dropout(x, rng, drop_prob=1.0)
    assert (y.reshape(4, -1).std(axis=1) >= 0).all()
    # At least one channel survives per sample.
    assert (np.abs(y).sum(axis=(1, 2)) > 0).all()

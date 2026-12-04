"""IMU-oriented stochastic augmentations for contrastive views."""

from __future__ import annotations

import numpy as np


def _as_batch(x: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        return arr[None, ...], True
    if arr.ndim != 3:
        raise ValueError(f"Expected (N,T,C) or (T,C), got {arr.shape}")
    return arr, False


def add_gaussian_noise(
    windows: np.ndarray,
    rng: np.random.Generator,
    sigma: float = 0.15,
) -> np.ndarray:
    x, squeeze = _as_batch(windows)
    out = x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return out[0] if squeeze else out


def amplitude_scale(
    windows: np.ndarray,
    rng: np.random.Generator,
    low: float = 0.7,
    high: float = 1.3,
) -> np.ndarray:
    x, squeeze = _as_batch(windows)
    scales = rng.uniform(low, high, size=(x.shape[0], 1, x.shape[2])).astype(np.float32)
    out = x * scales
    return out[0] if squeeze else out


def time_crop_resize(
    windows: np.ndarray,
    rng: np.random.Generator,
    min_ratio: float = 0.7,
) -> np.ndarray:
    """Crop a contiguous temporal segment and interpolate back to length T."""
    x, squeeze = _as_batch(windows)
    n, t, c = x.shape
    out = np.empty_like(x)
    for i in range(n):
        ratio = rng.uniform(min_ratio, 1.0)
        crop = max(int(round(t * ratio)), 4)
        start = int(rng.integers(0, t - crop + 1))
        segment = x[i, start : start + crop]
        idx = np.linspace(0.0, crop - 1, t)
        base = np.arange(crop, dtype=np.float64)
        resized = np.empty((t, c), dtype=np.float32)
        for ch in range(c):
            resized[:, ch] = np.interp(idx, base, segment[:, ch]).astype(np.float32)
        out[i] = resized
    return out[0] if squeeze else out


def channel_dropout(
    windows: np.ndarray,
    rng: np.random.Generator,
    drop_prob: float = 0.15,
) -> np.ndarray:
    x, squeeze = _as_batch(windows)
    mask = rng.random(size=(x.shape[0], 1, x.shape[2])) >= drop_prob
    # Keep at least one channel.
    for i in range(x.shape[0]):
        if not mask[i].any():
            mask[i, 0, int(rng.integers(0, x.shape[2]))] = True
    out = x * mask.astype(np.float32)
    return out[0] if squeeze else out


def axis_rotation_2d(
    windows: np.ndarray,
    rng: np.random.Generator,
    max_angle_rad: float = 0.45,
) -> np.ndarray:
    """Rotate the XY accelerometer and gyroscope pairs by a random yaw."""
    x, squeeze = _as_batch(windows)
    if x.shape[-1] < 6:
        return x[0] if squeeze else x
    out = x.copy()
    for i in range(x.shape[0]):
        theta = float(rng.uniform(-max_angle_rad, max_angle_rad))
        c, s = np.cos(theta), np.sin(theta)
        for pair in ((0, 1), (3, 4)):
            a = out[i, :, pair[0]].copy()
            b = out[i, :, pair[1]].copy()
            out[i, :, pair[0]] = c * a - s * b
            out[i, :, pair[1]] = s * a + c * b
    return out[0] if squeeze else out


def time_mask(
    windows: np.ndarray,
    rng: np.random.Generator,
    max_frac: float = 0.2,
) -> np.ndarray:
    """Zero a random contiguous temporal span (SpecAugment-style)."""
    x, squeeze = _as_batch(windows)
    n, t, _ = x.shape
    out = x.copy()
    for i in range(n):
        width = int(rng.integers(1, max(2, int(t * max_frac) + 1)))
        start = int(rng.integers(0, t - width + 1))
        out[i, start : start + width] = 0.0
    return out[0] if squeeze else out


def augment_view(
    windows: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compose a random subset of IMU augmentations into one contrastive view."""
    x, squeeze = _as_batch(windows)
    out = x.copy()
    ops = [
        lambda a, r: add_gaussian_noise(a, r, sigma=float(r.uniform(0.05, 0.25))),
        lambda a, r: amplitude_scale(a, r),
        lambda a, r: time_crop_resize(a, r),
        lambda a, r: channel_dropout(a, r, drop_prob=0.12),
        lambda a, r: axis_rotation_2d(a, r),
        lambda a, r: time_mask(a, r, max_frac=0.15),
    ]
    # Apply 2–4 random ops.
    n_ops = int(rng.integers(2, 5))
    chosen = rng.choice(len(ops), size=n_ops, replace=False)
    for j in chosen:
        out = ops[j](out, rng)
    return out[0] if squeeze else out


def two_views(
    windows: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two independently augmented views of the same windows."""
    return augment_view(windows, rng), augment_view(windows, rng)

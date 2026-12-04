"""Window normalisation helpers."""

from __future__ import annotations

import numpy as np


def zscore_windows(windows: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-window, per-channel z-score. Input shape (N, T, C) or (T, C)."""
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim == 2:
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        return ((x - mean) / (std + eps)).astype(np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected (N,T,C) or (T,C), got {x.shape}")
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return ((x - mean) / (std + eps)).astype(np.float32)


def to_channel_first(windows: np.ndarray) -> np.ndarray:
    """(N, T, C) -> (N, C, T)."""
    x = np.asarray(windows)
    if x.ndim != 3:
        raise ValueError(f"Expected (N,T,C), got {x.shape}")
    return np.transpose(x, (0, 2, 1))

"""Deterministic synthetic-demo IMU windows for activity recognition demos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

ACTIVITY_NAMES: tuple[str, ...] = (
    "still",
    "walk",
    "run",
    "jump",
    "squat",
    "wave",
)

N_CHANNELS = 6  # acc_xyz + gyr_xyz


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters for the synthetic-demo corpus.

    Waveforms are hand-designed. Subject ids inject large gain / bias / orientation
    shifts so that raw 1-shot memorisation transfers poorly across people, while
    contrastive augmentations (scale, rotation, noise, time warp) match the
    invariances needed at test time. Nothing here is a physiological model.
    """

    n_subjects: int = 8
    windows_per_class: int = 40
    window_length: int = 64
    sample_rate_hz: float = 50.0
    n_channels: int = N_CHANNELS
    seed: int = 2026


def _activity_base(
    name: str,
    t: np.ndarray,
    rng: np.random.Generator,
    *,
    freq_jitter: float = 0.0,
) -> np.ndarray:
    """Return a (T, 6) clean template for one activity."""
    x = np.zeros((t.size, N_CHANNELS), dtype=np.float64)
    if name == "still":
        x[:, 2] = 9.81
        x[:, 0] += 0.15 * np.sin(2 * np.pi * (0.2 + 0.05 * freq_jitter) * t)
        x += rng.normal(0.0, 0.08, size=x.shape)
        return x

    if name == "walk":
        f = 1.55 * (1.0 + 0.08 * freq_jitter)
        x[:, 0] = 1.1 * np.sin(2 * np.pi * f * t)
        x[:, 1] = 0.45 * np.sin(2 * np.pi * f * t + 0.5)
        x[:, 2] = 9.81 + 1.5 * np.sin(2 * np.pi * 2 * f * t)
        x[:, 3] = 0.55 * np.sin(2 * np.pi * f * t + 0.2)
        x[:, 5] = 0.35 * np.cos(2 * np.pi * f * t)
        return x

    if name == "run":
        f = 2.15 * (1.0 + 0.08 * freq_jitter)
        x[:, 0] = 1.9 * np.sin(2 * np.pi * f * t)
        x[:, 1] = 0.7 * np.sin(2 * np.pi * f * t + 0.5)
        x[:, 2] = 9.81 + 2.8 * np.sin(2 * np.pi * 2 * f * t)
        x[:, 3] = 1.0 * np.sin(2 * np.pi * f * t)
        x[:, 4] = 0.45 * np.cos(2 * np.pi * f * t)
        x[:, 5] = 0.55 * np.sin(2 * np.pi * f * t + 1.0)
        return x

    if name == "jump":
        period = max(int(0.55 * (t.size / (t[-1] - t[0] + 1e-9))), 8)
        pulses = np.zeros_like(t)
        offset = int(rng.integers(0, max(period // 3, 1)))
        for i in range(2 + offset, t.size - 2, period):
            pulses[i] = 1.0
            pulses[min(i + 1, t.size - 1)] = 0.45
        x[:, 2] = 9.81 + 10.0 * pulses
        x[:, 0] = 0.9 * pulses
        x[:, 5] = 1.8 * pulses
        return x

    if name == "squat":
        f = 0.5 * (1.0 + 0.1 * freq_jitter)
        envelope = 0.5 * (1.0 - np.cos(2 * np.pi * f * t))
        x[:, 2] = 9.81 - 3.0 * envelope
        x[:, 0] = 0.5 * envelope
        x[:, 4] = 1.0 * np.sin(2 * np.pi * f * t)
        return x

    if name == "wave":
        f = 1.9 * (1.0 + 0.1 * freq_jitter)
        x[:, 0] = 2.6 * np.sin(2 * np.pi * f * t)
        x[:, 1] = 2.0 * np.cos(2 * np.pi * f * t)
        x[:, 2] = 9.81 + 0.35 * np.sin(2 * np.pi * f * t)
        x[:, 3] = 2.2 * np.cos(2 * np.pi * f * t)
        x[:, 4] = 1.5 * np.sin(2 * np.pi * f * t + 0.7)
        return x

    raise ValueError(f"Unknown activity: {name}")


@dataclass(frozen=True)
class _SubjectFrame:
    theta: float
    gain: np.ndarray
    bias: np.ndarray
    tilt: float
    noise_std: float
    habit_f: float
    habit_phase: float


def _draw_subject_frame(rng: np.random.Generator, subject: int) -> _SubjectFrame:
    return _SubjectFrame(
        theta=float(rng.uniform(-0.9, 0.9)),
        gain=rng.uniform(0.55, 1.55, size=(N_CHANNELS,)),
        bias=rng.normal(0.0, 0.6, size=(N_CHANNELS,)),
        tilt=float(rng.uniform(-0.35, 0.35)),
        noise_std=float(rng.uniform(0.25, 0.55)),
        habit_f=0.35 + 0.05 * (subject % 3),
        habit_phase=float(subject),
    )


def _apply_frame(
    sample: np.ndarray,
    frame: _SubjectFrame,
    rng: np.random.Generator,
    t: np.ndarray,
) -> np.ndarray:
    out = sample.copy()
    c, s = np.cos(frame.theta), np.sin(frame.theta)
    for pair in ((0, 1), (3, 4)):
        a = out[:, pair[0]].copy()
        b = out[:, pair[1]].copy()
        out[:, pair[0]] = c * a - s * b
        out[:, pair[1]] = s * a + c * b
    out[:, 0] += frame.tilt * 9.81 * 0.15
    out[:, 2] -= abs(frame.tilt) * 9.81 * 0.05
    out = out * frame.gain + frame.bias
    out[:, 1] += 0.4 * np.sin(2 * np.pi * frame.habit_f * t + frame.habit_phase)
    out += rng.normal(0.0, frame.noise_std, size=out.shape)
    return out


def generate_synthetic_dataset(
    config: SyntheticConfig | None = None,
    *,
    activity_names: Sequence[str] = ACTIVITY_NAMES,
) -> dict[str, np.ndarray | list[str] | float | int]:
    """Build a labelled synthetic-demo corpus."""
    cfg = config or SyntheticConfig()
    names = list(activity_names)
    n_classes = len(names)
    n = cfg.n_subjects * n_classes * cfg.windows_per_class
    windows = np.zeros((n, cfg.window_length, cfg.n_channels), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    subject_ids = np.zeros(n, dtype=np.int64)

    t = np.arange(cfg.window_length, dtype=np.float64) / cfg.sample_rate_hz
    idx = 0
    root = np.random.default_rng(cfg.seed)

    for subject in range(cfg.n_subjects):
        sub_rng = np.random.default_rng(int(root.integers(0, 2**31 - 1)))
        frame = _draw_subject_frame(sub_rng, subject)
        subject_stream = int(sub_rng.integers(0, 2**31 - 1))

        for class_id, name in enumerate(names):
            for w_i in range(cfg.windows_per_class):
                win_rng = np.random.default_rng(subject_stream + 10007 * class_id + 17 * w_i)
                freq_jitter = float(win_rng.uniform(-1.0, 1.0))
                phase = float(win_rng.uniform(0.0, 2 * np.pi))
                stretch = float(win_rng.uniform(0.85, 1.15))
                src_len = max(int(round(cfg.window_length * stretch)), cfg.window_length // 2)
                t_src = np.linspace(0.0, t[-1], src_len) + phase * 0.01
                base_src = _activity_base(name, t_src, win_rng, freq_jitter=freq_jitter)
                out = np.zeros((cfg.window_length, cfg.n_channels), dtype=np.float64)
                for ch in range(cfg.n_channels):
                    out[:, ch] = np.interp(
                        np.linspace(0.0, 1.0, cfg.window_length),
                        np.linspace(0.0, 1.0, src_len),
                        base_src[:, ch],
                    )
                framed = _apply_frame(out, frame, win_rng, t)
                windows[idx] = framed.astype(np.float32)
                labels[idx] = class_id
                subject_ids[idx] = subject
                idx += 1

    assert idx == n
    return {
        "windows": windows,
        "labels": labels,
        "subject_ids": subject_ids,
        "activity_names": names,
        "sample_rate_hz": float(cfg.sample_rate_hz),
        "window_length": int(cfg.window_length),
        "seed": int(cfg.seed),
        "source": "synthetic-demo",
        "n_subjects": int(cfg.n_subjects),
        "windows_per_class": int(cfg.windows_per_class),
    }


def default_subject_split(
    subject_ids: np.ndarray,
    *,
    n_test_subjects: int = 2,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the last ``n_test_subjects`` (sorted) as a subject-independent test set."""
    del seed
    subjects = np.sort(np.unique(subject_ids))
    if subjects.size <= n_test_subjects:
        raise ValueError("Need more subjects than n_test_subjects")
    test_subjects = set(subjects[-n_test_subjects:].tolist())
    train_mask = np.array([s not in test_subjects for s in subject_ids], dtype=bool)
    test_mask = ~train_mask
    return train_mask, test_mask

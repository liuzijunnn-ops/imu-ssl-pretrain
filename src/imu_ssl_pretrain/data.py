"""Helpers for loading / saving windowed IMU corpora."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from imu_ssl_pretrain.synthetic import SyntheticConfig, generate_synthetic_dataset


def default_data_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "synthetic_demo.npz"


def save_dataset(path: Path | str, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    activity_names = np.asarray(data["activity_names"], dtype=object)
    np.savez_compressed(
        path,
        windows=data["windows"],
        labels=data["labels"],
        subject_ids=data["subject_ids"],
        activity_names=activity_names,
        sample_rate_hz=np.asarray(data["sample_rate_hz"]),
        window_length=np.asarray(data["window_length"]),
        seed=np.asarray(data["seed"]),
        source=np.asarray(data.get("source", "synthetic-demo")),
    )
    return path


def load_dataset(path: Path | str) -> dict:
    path = Path(path)
    with np.load(path, allow_pickle=True) as z:
        activity_names = [str(x) for x in z["activity_names"].tolist()]
        return {
            "windows": z["windows"].astype(np.float32),
            "labels": z["labels"].astype(np.int64),
            "subject_ids": z["subject_ids"].astype(np.int64),
            "activity_names": activity_names,
            "sample_rate_hz": float(z["sample_rate_hz"]),
            "window_length": int(z["window_length"]),
            "seed": int(z["seed"]),
            "source": str(z["source"]) if "source" in z.files else "unknown",
        }


def ensure_synthetic_demo(path: Path | str | None = None, config: SyntheticConfig | None = None) -> Path:
    """Write the bundled synthetic-demo npz if missing, return its path."""
    path = Path(path) if path is not None else default_data_path()
    if path.exists():
        return path
    data = generate_synthetic_dataset(config or SyntheticConfig())
    return save_dataset(path, data)

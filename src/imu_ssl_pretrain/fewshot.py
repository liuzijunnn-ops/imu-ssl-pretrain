"""k-shot splits and downstream training protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from imu_ssl_pretrain.encoder import Classifier, IMUEncoder
from imu_ssl_pretrain.windows import to_channel_first, zscore_windows

Protocol = Literal["scratch", "linear_probe", "finetune"]


@dataclass(frozen=True)
class FewShotSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray
    k: int
    seed: int


def make_kshot_indices(
    labels: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    k: int,
    seed: int,
    n_classes: int | None = None,
) -> np.ndarray:
    """Sample ``k`` labelled indices per class from ``candidate_mask``."""
    y = np.asarray(labels)
    mask = np.asarray(candidate_mask, dtype=bool)
    if n_classes is None:
        n_classes = int(y.max()) + 1
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for c in range(n_classes):
        pool = np.flatnonzero(mask & (y == c))
        if pool.size < k:
            raise ValueError(f"Class {c} has only {pool.size} candidates, need k={k}")
        pick = rng.choice(pool, size=k, replace=False)
        chosen.extend(int(i) for i in pick)
    return np.asarray(sorted(chosen), dtype=np.int64)


def _torch_device() -> torch.device:
    return torch.device("cpu")


def _prepare_xy(
    windows: np.ndarray,
    labels: np.ndarray,
    idx: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = zscore_windows(windows[idx])
    x = to_channel_first(x)
    y = labels[idx].astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def train_classifier(
    encoder: IMUEncoder,
    windows: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    *,
    protocol: Protocol,
    n_classes: int,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 0,
) -> Classifier:
    """Train under one of the three few-shot protocols."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))

    model = Classifier(encoder, n_classes=n_classes)
    if protocol == "scratch":
        # Re-init a fresh encoder of the same architecture.
        model = Classifier(
            IMUEncoder(
                in_channels=encoder.features[0].in_channels,
                hidden=encoder.features[0].out_channels,
                embed_dim=encoder.embed_dim,
            ),
            n_classes=n_classes,
        )
    elif protocol == "linear_probe":
        for p in model.encoder.parameters():
            p.requires_grad = False
        model.encoder.eval()
    elif protocol == "finetune":
        pass
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    device = _torch_device()
    model.to(device)
    x_train, y_train = _prepare_xy(windows, labels, train_idx)
    ds = TensorDataset(x_train, y_train)
    # Drop-last only when we have enough samples for a full batch.
    drop_last = len(ds) >= batch_size * 2
    loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(ds)),
        shuffle=True,
        drop_last=drop_last,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    if protocol == "linear_probe":
        model.encoder.eval()

    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            if protocol == "linear_probe":
                with torch.no_grad():
                    feats = model.encoder(xb)
                logits = model.head(feats)
            else:
                logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model: Classifier, windows: np.ndarray, idx: np.ndarray) -> np.ndarray:
    device = _torch_device()
    model.eval()
    x, _ = _prepare_xy(windows, np.zeros(windows.shape[0], dtype=np.int64), idx)
    logits = model(x.to(device))
    return logits.argmax(dim=1).cpu().numpy()


def evaluate_split(
    model: Classifier,
    windows: np.ndarray,
    labels: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, float]:
    y_true = labels[test_idx]
    y_pred = predict(model, windows, test_idx)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def clone_encoder(encoder: IMUEncoder) -> IMUEncoder:
    """Deep-copy encoder weights into a new module instance."""
    twin = IMUEncoder(
        in_channels=encoder.features[0].in_channels,
        hidden=encoder.features[0].out_channels,
        embed_dim=encoder.embed_dim,
    )
    twin.load_state_dict(encoder.state_dict())
    return twin

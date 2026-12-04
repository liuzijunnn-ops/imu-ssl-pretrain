"""Contrastive pretraining loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from imu_ssl_pretrain.augment import two_views
from imu_ssl_pretrain.encoder import ContrastiveModel, n_parameters, nt_xent_loss
from imu_ssl_pretrain.windows import to_channel_first, zscore_windows


def pretrain_encoder(
    windows: np.ndarray,
    *,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    temperature: float = 0.2,
    seed: int = 2026,
    in_channels: int | None = None,
    hidden: int = 32,
    embed_dim: int = 64,
    proj_dim: int = 32,
    device: str | torch.device | None = None,
) -> ContrastiveModel:
    """Run SimCLR-style pretraining on unlabelled IMU windows.

    ``windows`` is (N, T, C). Returns the trained ``ContrastiveModel`` (encoder
    + projector). Only the encoder is typically kept for downstream use.
    """
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    rng = np.random.default_rng(seed)

    x = zscore_windows(windows)
    if in_channels is None:
        in_channels = int(x.shape[-1])

    model = ContrastiveModel(
        in_channels=in_channels,
        hidden=hidden,
        embed_dim=embed_dim,
        proj_dim=proj_dim,
    )
    dev = torch.device(device) if device is not None else torch.device("cpu")
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Indices loader — augmentations are applied on the fly in numpy.
    idx = np.arange(x.shape[0], dtype=np.int64)
    ds = TensorDataset(torch.from_numpy(idx))
    effective_bs = min(batch_size, max(2, len(ds)))
    loader = DataLoader(ds, batch_size=effective_bs, shuffle=True, drop_last=len(ds) >= effective_bs * 2)

    model.train()
    history: list[float] = []
    for _epoch in range(epochs):
        epoch_losses: list[float] = []
        for (batch_idx,) in loader:
            sel = batch_idx.numpy()
            if sel.shape[0] < 2:
                continue
            v1, v2 = two_views(x[sel], rng)
            t1 = torch.from_numpy(to_channel_first(v1)).to(dev)
            t2 = torch.from_numpy(to_channel_first(v2)).to(dev)
            opt.zero_grad(set_to_none=True)
            _, p1 = model(t1)
            _, p2 = model(t2)
            loss = nt_xent_loss(p1, p2, temperature=temperature)
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))
        if epoch_losses:
            history.append(float(np.mean(epoch_losses)))

    model.history = history  # type: ignore[attr-defined]
    model.n_params = n_parameters(model)  # type: ignore[attr-defined]
    return model


def save_encoder(model: ContrastiveModel, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": model.encoder.state_dict(),
        "in_channels": model.encoder.features[0].in_channels,
        "hidden": model.encoder.features[0].out_channels,
        "embed_dim": model.encoder.embed_dim,
    }
    torch.save(payload, path)
    return path


def load_encoder(path: Path | str) -> "torch.nn.Module":
    from imu_ssl_pretrain.encoder import IMUEncoder

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    enc = IMUEncoder(
        in_channels=int(payload["in_channels"]),
        hidden=int(payload["hidden"]),
        embed_dim=int(payload["embed_dim"]),
    )
    enc.load_state_dict(payload["encoder"])
    return enc

"""Compact 1-D CNN encoder and projection / classification heads."""

from __future__ import annotations

import torch
from torch import nn


class IMUEncoder(nn.Module):
    """Small temporal CNN mapping (B, C, T) -> (B, D) embeddings."""

    def __init__(
        self,
        in_channels: int = 6,
        hidden: int = 32,
        embed_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, dilation=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, embed_dim, kernel_size=5, padding=2, dilation=4),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return self.pool(h).squeeze(-1)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 64, hidden: int = 64, out_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ClassificationHead(nn.Module):
    def __init__(self, in_dim: int = 64, n_classes: int = 6) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class ContrastiveModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        hidden: int = 32,
        embed_dim: int = 64,
        proj_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = IMUEncoder(
            in_channels=in_channels,
            hidden=hidden,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.projector = ProjectionHead(embed_dim, hidden=embed_dim, out_dim=proj_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        p = self.projector(z)
        return z, p


class Classifier(nn.Module):
    """Encoder + linear head for supervised / fine-tune / linear-probe training."""

    def __init__(self, encoder: IMUEncoder, n_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = ClassificationHead(encoder.embed_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """SimCLR NT-Xent on a minibatch of paired views."""
    z1 = nn.functional.normalize(z1, dim=1)
    z2 = nn.functional.normalize(z2, dim=1)
    batch = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    mask = torch.eye(2 * batch, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)
    positives = torch.cat(
        [torch.arange(batch, 2 * batch, device=z.device), torch.arange(0, batch, device=z.device)],
        dim=0,
    )
    loss = nn.functional.cross_entropy(sim, positives)
    return loss

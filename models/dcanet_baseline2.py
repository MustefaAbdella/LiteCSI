"""DCANet variant with a nonlinear frontend and no frontend BatchNorm."""

from __future__ import annotations

import torch
from torch import nn

from .dcanet import (
    CHANNELS,
    DCANetDecoder,
    DCANetEncoder,
    _check_feature_map,
    _latent_dim,
)


class Baseline2Frontend(nn.Module):
    """Extract nonlinear asymmetric and dilated features without BatchNorm."""

    def __init__(self) -> None:
        super().__init__()
        self.main_branch = nn.Sequential(
            nn.Conv2d(CHANNELS, CHANNELS, 5, padding=2),
            nn.PReLU(CHANNELS, init=0.3),
            nn.Conv2d(
                CHANNELS,
                CHANNELS,
                (3, 1),
                padding=(1, 0),
            ),
            nn.PReLU(CHANNELS, init=0.3),
            nn.Conv2d(
                CHANNELS,
                CHANNELS,
                (1, 3),
                padding=(0, 1),
            ),
            nn.PReLU(CHANNELS, init=0.3),
            nn.Conv2d(
                CHANNELS,
                CHANNELS,
                3,
                padding=2,
                dilation=2,
            ),
        )
        self.parallel_branch = nn.Conv2d(CHANNELS, 32, 1)
        self.activation = nn.PReLU(34, init=0.3)
        self.fusion = nn.Conv2d(34, CHANNELS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_feature_map(x)
        features = torch.cat(
            (
                self.main_branch(x),
                self.parallel_branch(x),
            ),
            dim=1,
        )
        return self.fusion(self.activation(features))


class DCANetBaseline2Encoder(DCANetEncoder):
    """DCANet encoder using the BatchNorm-free nonlinear frontend."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__(reduction)
        self.frontend = Baseline2Frontend()


class DCANetBaseline2(nn.Module):
    """Complete DCANet baseline2 encoder-decoder."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()
        self.reduction = reduction
        self.latent_dim = _latent_dim(reduction)
        self.encoder = DCANetBaseline2Encoder(reduction)
        self.decoder = DCANetDecoder(reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

"""ADCANet ablation with an STNet-style encoder frontend.

The model keeps the DCANet STB, scale path, compression layer and
complete decoder. The encoder uses the STNet two-convolution frontend
and a residual connection from the raw input CSI.
"""

from __future__ import annotations

import torch
from torch import nn

from .dcanet import DCANet, DCANetEncoder


class STNetFrontend(nn.Sequential):
    """STNet convolutional frontend: 1×1 followed by 5×5."""

    def __init__(self) -> None:
        super().__init__(
            nn.Conv2d(
                2,
                16,
                kernel_size=1,
                stride=1,
            ),
            nn.Conv2d(
                16,
                2,
                kernel_size=5,
                stride=1,
                padding=2,
            ),
        )


class ADCANetEncoder(DCANetEncoder):
    """DCANet encoder body with STNet frontend and raw-input residual."""

    def __init__(
        self,
        reduction: int = 16,
    ) -> None:
        super().__init__(reduction=reduction)

        self.frontend = STNetFrontend()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if (
            x.ndim != 4
            or tuple(x.shape[1:]) != (2, 32, 32)
        ):
            raise ValueError(
                "Expected input shape B×2×32×32."
            )

        input_residual = x
        frontend_features = self.frontend(x)

        refined_features = self.stb(
            frontend_features
        )

        refined_features = self.pre_scale_norm(
            refined_features
        )

        refined_features = self.upsample(
            refined_features
        )

        refined_features = self.downsample(
            refined_features
        )

        encoded_features = self.output_norm(
            input_residual + refined_features
        )

        return self.compression(
            encoded_features.flatten(start_dim=1)
        )


class ADCANet(DCANet):
    """DCANet with the agreed STNet-style encoder ablation."""

    def __init__(
        self,
        reduction: int = 16,
    ) -> None:
        super().__init__(reduction=reduction)

        self.encoder = ADCANetEncoder(
            reduction=reduction
        )

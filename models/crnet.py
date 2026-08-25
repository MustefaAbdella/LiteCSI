"""CRNet published and controlled baseline architectures."""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

import torch
from torch import Tensor, nn


_TOTAL_SIZE = 2 * 32 * 32
_SUPPORTED_REDUCTIONS = {4, 8, 16, 32, 64}


class _ConvBN(nn.Sequential):
    """Convolution followed by BatchNorm, matching official CRNet."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
    ) -> None:
        if isinstance(kernel_size, int):
            padding = (kernel_size - 1) // 2
        else:
            kernel_size = tuple(kernel_size)

            if len(kernel_size) != 2:
                raise ValueError(
                    "kernel_size must contain two dimensions."
                )

            padding = tuple(
                (size - 1) // 2 for size in kernel_size
            )

        super().__init__(
            OrderedDict(
                [
                    (
                        "conv",
                        nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size,
                            stride=1,
                            padding=padding,
                            bias=False,
                        ),
                    ),
                    (
                        "bn",
                        nn.BatchNorm2d(out_channels),
                    ),
                ]
            )
        )


def _validate_reduction(reduction: int) -> None:
    if reduction not in _SUPPORTED_REDUCTIONS:
        raise ValueError(
            "reduction must be one of "
            f"{sorted(_SUPPORTED_REDUCTIONS)}."
        )


def _initialize_crnet(module: nn.Module) -> None:
    """Apply the official CRNet initialization contract."""

    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)

        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.constant_(layer.weight, 1.0)
            nn.init.constant_(layer.bias, 0.0)


class CRBlock(nn.Module):
    """Original multi-resolution residual CRNet decoder block."""

    def __init__(self) -> None:
        super().__init__()

        self.path1 = nn.Sequential(
            OrderedDict(
                [
                    ("conv3x3", _ConvBN(2, 7, 3)),
                    (
                        "relu1",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("conv1x9", _ConvBN(7, 7, (1, 9))),
                    (
                        "relu2",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("conv9x1", _ConvBN(7, 7, (9, 1))),
                ]
            )
        )

        self.path2 = nn.Sequential(
            OrderedDict(
                [
                    ("conv1x5", _ConvBN(2, 7, (1, 5))),
                    (
                        "relu",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("conv5x1", _ConvBN(7, 7, (5, 1))),
                ]
            )
        )

        self.conv1x1 = _ConvBN(14, 2, 1)
        self.relu = nn.LeakyReLU(
            negative_slope=0.3,
            inplace=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        path1 = self.path1(x)
        path2 = self.path2(x)

        output = torch.cat((path1, path2), dim=1)
        output = self.relu(output)
        output = self.conv1x1(output)
        output = self.relu(output + identity)

        return output


class CRNetEncoder(nn.Module):
    """Official CRNet encoder mapping CSI to a latent vector."""

    def __init__(self, reduction: int = 4) -> None:
        super().__init__()

        _validate_reduction(reduction)

        self.reduction = reduction
        self.latent_dim = _TOTAL_SIZE // reduction

        self.path1 = nn.Sequential(
            OrderedDict(
                [
                    ("conv3x3_bn", _ConvBN(2, 2, 3)),
                    (
                        "relu1",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("conv1x9_bn", _ConvBN(2, 2, (1, 9))),
                    (
                        "relu2",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("conv9x1_bn", _ConvBN(2, 2, (9, 1))),
                ]
            )
        )

        self.path2 = _ConvBN(2, 2, 3)

        self.fusion = nn.Sequential(
            OrderedDict(
                [
                    (
                        "relu1",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("conv1x1_bn", _ConvBN(4, 2, 1)),
                    (
                        "relu2",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                ]
            )
        )

        self.fc = nn.Linear(
            _TOTAL_SIZE,
            self.latent_dim,
        )

        _initialize_crnet(self)

    def forward(self, x: Tensor) -> Tensor:
        path1 = self.path1(x)
        path2 = self.path2(x)

        output = torch.cat((path1, path2), dim=1)
        output = self.fusion(output)
        output = torch.flatten(output, start_dim=1)
        output = self.fc(output)

        return output


class CRNetDecoder(nn.Module):
    """Shared CRNet decoder backbone with a linear output."""

    def __init__(self, reduction: int = 4) -> None:
        super().__init__()

        _validate_reduction(reduction)

        self.reduction = reduction
        self.latent_dim = _TOTAL_SIZE // reduction

        self.fc = nn.Linear(
            self.latent_dim,
            _TOTAL_SIZE,
        )

        self.features = nn.Sequential(
            OrderedDict(
                [
                    ("conv5x5_bn", _ConvBN(2, 2, 5)),
                    (
                        "relu",
                        nn.LeakyReLU(
                            negative_slope=0.3,
                            inplace=True,
                        ),
                    ),
                    ("CRBlock1", CRBlock()),
                    ("CRBlock2", CRBlock()),
                ]
            )
        )

        _initialize_crnet(self)

    def forward(self, latent: Tensor) -> Tensor:
        batch_size = latent.shape[0]

        output = self.fc(latent)
        output = output.reshape(
            batch_size,
            2,
            32,
            32,
        )
        output = self.features(output)

        return output


class CRNetPublished(nn.Module):
    """Official source-domain CRNet with terminal sigmoid."""

    def __init__(self, reduction: int = 4) -> None:
        super().__init__()

        self.reduction = reduction
        self.encoder = CRNetEncoder(reduction)
        self.decoder = CRNetDecoder(reduction)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return self.sigmoid(reconstruction)


class CRNetControl(nn.Module):
    """Standardized-domain CRNet with unrestricted linear output."""

    def __init__(self, reduction: int = 4) -> None:
        super().__init__()

        self.reduction = reduction
        self.encoder = CRNetEncoder(reduction)
        self.decoder = CRNetDecoder(reduction)

    def forward(self, x: Tensor) -> Tensor:
        latent = self.encoder(x)
        return self.decoder(latent)

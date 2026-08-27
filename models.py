"""CRNet baselines and, later, the proposed LiteCSI model."""

import torch
from torch import nn


CSI_SIZE = 2 * 32 * 32
REDUCTIONS = {4, 8, 16, 32, 64}


class ConvBN(nn.Sequential):
    """Convolution followed by batch normalization."""

    def __init__(self, in_channels, out_channels, kernel_size):
        if isinstance(kernel_size, int):
            padding = (kernel_size - 1) // 2
        else:
            padding = tuple(
                (size - 1) // 2
                for size in kernel_size
            )

        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )


def initialize(module):
    """Use the initialization of the published CRNet code."""

    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)

        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


class CRBlock(nn.Module):
    """Multi-resolution residual reconstruction block."""

    def __init__(self):
        super().__init__()

        self.path1 = nn.Sequential(
            ConvBN(2, 7, 3),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(7, 7, (1, 9)),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(7, 7, (9, 1)),
        )

        self.path2 = nn.Sequential(
            ConvBN(2, 7, (1, 5)),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(7, 7, (5, 1)),
        )

        self.fuse = ConvBN(14, 2, 1)
        self.activation = nn.LeakyReLU(0.3, inplace=True)

    def forward(self, x):
        features = torch.cat(
            (self.path1(x), self.path2(x)),
            dim=1,
        )
        features = self.activation(features)
        return self.activation(self.fuse(features) + x)


class CRNetEncoder(nn.Module):
    """Map a CSI tensor to its compressed latent vector."""

    def __init__(self, reduction=4):
        super().__init__()

        if reduction not in REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {sorted(REDUCTIONS)}."
            )

        self.latent_dim = CSI_SIZE // reduction

        self.path1 = nn.Sequential(
            ConvBN(2, 2, 3),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(2, 2, (1, 9)),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(2, 2, (9, 1)),
        )

        self.path2 = ConvBN(2, 2, 3)

        self.fuse = nn.Sequential(
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(4, 2, 1),
            nn.LeakyReLU(0.3, inplace=True),
        )

        self.fc = nn.Linear(
            CSI_SIZE,
            self.latent_dim,
        )

        initialize(self)

    def forward(self, x):
        features = torch.cat(
            (self.path1(x), self.path2(x)),
            dim=1,
        )
        features = self.fuse(features)
        return self.fc(torch.flatten(features, 1))


class CRNetDecoder(nn.Module):
    """Reconstruct a CSI tensor from a latent vector."""

    def __init__(self, reduction=4):
        super().__init__()

        if reduction not in REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {sorted(REDUCTIONS)}."
            )

        self.latent_dim = CSI_SIZE // reduction
        self.fc = nn.Linear(self.latent_dim, CSI_SIZE)

        self.features = nn.Sequential(
            ConvBN(2, 2, 5),
            nn.LeakyReLU(0.3, inplace=True),
            CRBlock(),
            CRBlock(),
        )

        initialize(self)

    def forward(self, latent):
        output = self.fc(latent)
        output = output.reshape(-1, 2, 32, 32)
        return self.features(output)


class CRNetPublished(nn.Module):
    """Published CRNet with a terminal sigmoid."""

    def __init__(self, reduction=4):
        super().__init__()

        self.encoder = CRNetEncoder(reduction)
        self.decoder = CRNetDecoder(reduction)

    def forward(self, x):
        latent = self.encoder(x)
        return torch.sigmoid(self.decoder(latent))


class CRNetControl(nn.Module):
    """CRNet adapted to standardized, unbounded CSI."""

    def __init__(self, reduction=4):
        super().__init__()

        self.encoder = CRNetEncoder(reduction)
        self.decoder = CRNetDecoder(reduction)

    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent)

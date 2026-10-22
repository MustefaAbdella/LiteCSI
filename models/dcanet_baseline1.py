"""DCANet Baseline1: encoder without ADCB."""

from torch import nn

from .dcanet import DCANetDecoder, STB


class DCANetBaseline1Encoder(nn.Module):
    def __init__(self, reduction=16):
        super().__init__()

        if reduction not in (4, 8, 16, 32, 64):
            raise ValueError("Supported reductions: 4, 8, 16, 32, 64.")

        self.latent_dim = 2048 // reduction

        self.stb = STB()
        self.pre_scale_norm = nn.LayerNorm(32, eps=1e-6)

        self.upsample = nn.ConvTranspose2d(
            2, 2, kernel_size=4, stride=2, padding=1
        )
        self.downsample = nn.Conv2d(
            2, 2, kernel_size=4, stride=2, padding=1
        )

        self.output_norm = nn.LayerNorm(32, eps=1e-6)
        self.compression = nn.Linear(2048, self.latent_dim)

    def forward(self, x):
        features = x

        x = self.stb(features)
        x = self.pre_scale_norm(x)
        x = self.upsample(x)
        x = self.downsample(x)
        x = self.output_norm(features + x)

        return self.compression(x.flatten(1))


class DCANetBaseline1(nn.Module):
    def __init__(self, reduction=16):
        super().__init__()

        self.reduction = reduction
        self.encoder = DCANetBaseline1Encoder(reduction)
        self.latent_dim = self.encoder.latent_dim
        self.decoder = DCANetDecoder(reduction)

    def forward(self, x):
        return self.decoder(self.encoder(x))

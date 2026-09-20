"""DCANet baseline with full-query, spatially reduced global attention."""

from __future__ import annotations

import torch
from torch import nn

from .dcanet import (
    CHANNELS,
    NUM_HEADS,
    SPATIAL_SIZE,
    SUPPORTED_REDUCTIONS,
    WINDOW_SIZE,
    ConvBN,
    CRBlock,
    LocalAttention,
    MLP,
    _check_feature_map,
    _latent_dim,
)


EMBED_DIM = SPATIAL_SIZE


class BaselineAsymmetricDilatedFrontend(nn.Module):
    """Original frontend retained for checkpoint compatibility."""

    def __init__(self) -> None:
        super().__init__()
        self.main_branch = nn.Sequential(
            nn.Conv2d(CHANNELS, CHANNELS, (3, 1), padding=(1, 0)),
            nn.Conv2d(CHANNELS, CHANNELS, (1, 3), padding=(0, 1)),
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


class GlobalAttention(nn.Module):
    """Full-resolution queries attending to spatially reduced keys and values."""

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        embed_dim: int = EMBED_DIM,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()

        if embed_dim % num_heads:
            raise ValueError(
                "embed_dim must be divisible by num_heads."
            )
        if SPATIAL_SIZE % WINDOW_SIZE:
            raise ValueError(
                "SPATIAL_SIZE must be divisible by WINDOW_SIZE."
            )

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.window_size = WINDOW_SIZE
        self.scale = self.head_dim**-0.5

        self.query_projection = nn.Conv2d(
            CHANNELS,
            embed_dim,
            kernel_size=1,
            bias=qkv_bias,
        )
        self.spatial_reduction = nn.Conv2d(
            CHANNELS,
            embed_dim,
            kernel_size=self.window_size,
            stride=self.window_size,
            bias=qkv_bias,
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.key_value_projection = nn.Linear(
            embed_dim,
            2 * embed_dim,
            bias=qkv_bias,
        )
        self.output_projection = nn.Conv2d(
            embed_dim,
            CHANNELS,
            kernel_size=1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_feature_map(x)

        batch, _, height, width = x.shape

        if (
            height % self.window_size
            or width % self.window_size
        ):
            raise ValueError(
                "Feature-map dimensions must be divisible "
                "by window_size."
            )

        query_tokens = height * width
        query = self.query_projection(x)
        query = query.flatten(2).transpose(1, 2)
        query = query.reshape(
            batch,
            query_tokens,
            self.num_heads,
            self.head_dim,
        ).permute(0, 2, 1, 3)

        reduced = self.spatial_reduction(x)
        reduced_height, reduced_width = reduced.shape[2:]

        if (
            reduced_height != height // self.window_size
            or reduced_width != width // self.window_size
        ):
            raise RuntimeError(
                "Spatial reduction produced an unexpected shape."
            )

        global_tokens = reduced_height * reduced_width
        reduced = reduced.flatten(2).transpose(1, 2)
        reduced = self.norm(reduced)

        key_value = self.key_value_projection(reduced)
        key_value = key_value.reshape(
            batch,
            global_tokens,
            2,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        key, value = key_value.unbind(0)

        attention = (
            query @ key.transpose(-2, -1)
        ) * self.scale
        attention = attention.softmax(dim=-1)
        output = attention @ value

        output = output.permute(0, 2, 1, 3).reshape(
            batch,
            query_tokens,
            self.embed_dim,
        )
        output = output.transpose(1, 2).reshape(
            batch,
            self.embed_dim,
            height,
            width,
        )
        return self.output_projection(output)


class STB(nn.Module):
    """Four-sublayer spatial transformer with reduced global attention."""

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.local_attention = LocalAttention(num_heads, qkv_bias)
        self.norm2 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.mlp1 = MLP()
        self.norm3 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.global_attention = GlobalAttention(
            num_heads=num_heads,
            embed_dim=EMBED_DIM,
            qkv_bias=qkv_bias,
        )
        self.norm4 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.mlp2 = MLP()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.local_attention(self.norm1(x))
        x = x + self.mlp1(self.norm2(x))
        x = x + self.global_attention(self.norm3(x))
        return x + self.mlp2(self.norm4(x))


class DCANetBaseline1Encoder(nn.Module):
    """DCANet encoder using full-query, reduced-key/value attention."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()
        self.reduction = reduction
        self.latent_dim = _latent_dim(reduction)

        self.frontend = BaselineAsymmetricDilatedFrontend()
        self.stb = STB()
        self.pre_scale_norm = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.upsample = nn.ConvTranspose2d(
            CHANNELS, CHANNELS, 4, stride=2, padding=1
        )
        self.downsample = nn.Conv2d(
            CHANNELS, CHANNELS, 4, stride=2, padding=1
        )
        self.output_norm = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.compression = nn.Linear(
            CHANNELS * SPATIAL_SIZE**2,
            self.latent_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.frontend(x)
        refined = self.stb(features)
        refined = self.pre_scale_norm(refined)
        refined = self.upsample(refined)
        refined = self.downsample(refined)
        encoded = self.output_norm(features + refined)
        return self.compression(encoded.flatten(1))


class DCANetBaseline1Decoder(nn.Module):
    """DCANet decoder using full-query, reduced-key/value attention."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()
        self.reduction = reduction
        self.latent_dim = _latent_dim(reduction)

        self.expansion = nn.Linear(
            self.latent_dim,
            CHANNELS * SPATIAL_SIZE**2,
        )
        self.cnn_stem = nn.Sequential(
            ConvBN(CHANNELS, CHANNELS, 5),
            nn.LeakyReLU(0.3, inplace=True),
            CRBlock(),
        )
        self.transformer_entry = nn.Conv2d(
            CHANNELS, CHANNELS, 5, padding=2
        )
        self.stb = STB()
        self.first_norm = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.upsample = nn.ConvTranspose2d(
            CHANNELS, CHANNELS, 4, stride=2, padding=1
        )
        self.downsample = nn.Conv2d(
            CHANNELS, CHANNELS, 4, stride=2, padding=1
        )
        self.second_norm = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.reconstruction = nn.Sigmoid()

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent tensor with shape B×{self.latent_dim}."
            )

        expanded = self.expansion(latent).reshape(
            latent.shape[0], CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE
        )
        cnn_features = self.cnn_stem(expanded)
        transformer_features = self.transformer_entry(expanded)

        reconstructed = self.stb(
            transformer_features + cnn_features
        )
        reconstructed = self.first_norm(reconstructed)
        reconstructed = self.upsample(reconstructed)
        reconstructed = self.downsample(reconstructed)
        reconstructed = self.stb(reconstructed + cnn_features)
        reconstructed = self.second_norm(reconstructed)
        return self.reconstruction(reconstructed)


class DCANetBaseline1(nn.Module):
    """Complete DCANet baseline with spatially reduced global attention."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()
        self.reduction = reduction
        self.latent_dim = _latent_dim(reduction)
        self.encoder = DCANetBaseline1Encoder(reduction)
        self.decoder = DCANetBaseline1Decoder(reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

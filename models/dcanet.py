"""DCANet components for CSI compression and reconstruction."""

from __future__ import annotations

import torch
from torch import nn


SPATIAL_SIZE = 32
CHANNELS = 2
WINDOW_SIZE = 8
NUM_HEADS = 4
SUPPORTED_REDUCTIONS = (4, 8, 16, 32, 64)


def _check_feature_map(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.shape[1:] != (
        CHANNELS,
        SPATIAL_SIZE,
        SPATIAL_SIZE,
    ):
        raise ValueError("Expected input shape B×2×32×32.")


def _latent_dim(reduction: int) -> int:
    if reduction not in SUPPORTED_REDUCTIONS:
        raise ValueError(
            f"reduction must be one of {SUPPORTED_REDUCTIONS}."
        )
    return CHANNELS * SPATIAL_SIZE**2 // reduction


class AsymmetricDilatedFrontend(nn.Module):
    """Extract nonlinear local and dilated features at full resolution."""

    def __init__(self) -> None:
        super().__init__()
        self.main_branch = nn.Sequential(
            nn.Conv2d(CHANNELS, CHANNELS, 5, padding=2),
            nn.PReLU(CHANNELS, init=0.3),
            ConvBN(CHANNELS, CHANNELS, (3, 1)),
            nn.PReLU(CHANNELS, init=0.3),
            ConvBN(CHANNELS, CHANNELS, (1, 3)),
            nn.PReLU(CHANNELS, init=0.3),
            ConvBN(
                CHANNELS,
                CHANNELS,
                3,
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


class LocalAttention(nn.Module):
    """Original locally grouped spatial attention."""

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()

        if SPATIAL_SIZE % num_heads:
            raise ValueError(
                "SPATIAL_SIZE must be divisible by num_heads."
            )
        if SPATIAL_SIZE % WINDOW_SIZE:
            raise ValueError(
                "SPATIAL_SIZE must be divisible by WINDOW_SIZE."
            )
        if WINDOW_SIZE % num_heads:
            raise ValueError(
                "WINDOW_SIZE must be divisible by num_heads."
            )

        self.num_heads = num_heads
        self.window_size = WINDOW_SIZE
        self.scale = (SPATIAL_SIZE // num_heads) ** -0.5
        self.qkv = nn.Linear(
            SPATIAL_SIZE,
            3 * SPATIAL_SIZE,
            bias=qkv_bias,
        )
        self.proj = nn.Linear(SPATIAL_SIZE, SPATIAL_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_feature_map(x)

        batch, channels, height, width = x.shape
        height_groups = height // self.window_size
        width_groups = width // self.window_size
        total_groups = height_groups * width_groups

        grouped = x.reshape(
            batch,
            channels,
            height_groups,
            self.window_size,
            width,
        )
        qkv = self.qkv(grouped).reshape(
            batch,
            channels,
            total_groups,
            -1,
            3,
            self.num_heads,
            self.window_size // self.num_heads,
        )
        query, key, value = qkv.permute(
            4,
            0,
            1,
            2,
            5,
            3,
            6,
        ).unbind(0)

        attention = (
            query @ key.transpose(-2, -1)
        ) * self.scale
        attention = attention.softmax(dim=-1)

        output = (attention @ value).transpose(2, 3)
        output = output.reshape(
            batch,
            height_groups,
            width_groups,
            self.window_size,
            self.window_size,
            channels,
        )
        output = output.transpose(2, 3).reshape(
            batch,
            channels,
            height,
            width,
        )
        return self.proj(output)


class GlobalAttention(nn.Module):
    """Full-resolution queries attending to spatially reduced context."""

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        embed_dim: int = SPATIAL_SIZE,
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


class MLP(nn.Module):
    """Width-preserving spatial-axis MLP."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(SPATIAL_SIZE, SPATIAL_SIZE)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(SPATIAL_SIZE, SPATIAL_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(x)))


class STB(nn.Module):
    """Original four-sublayer spatial transformer block."""

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.local_attention = LocalAttention(
            num_heads,
            qkv_bias,
        )
        self.norm2 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.mlp1 = MLP()
        self.norm3 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.global_attention = GlobalAttention(
            num_heads=num_heads,
            qkv_bias=qkv_bias,
        )
        self.norm4 = nn.LayerNorm(SPATIAL_SIZE, eps=1e-6)
        self.mlp2 = MLP()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.local_attention(self.norm1(x))
        x = x + self.mlp1(self.norm2(x))
        x = x + self.global_attention(self.norm3(x))
        return x + self.mlp2(self.norm4(x))


class DCANetEncoder(nn.Module):
    """Compress CSI using full-resolution CNN-attention features."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()
        self.reduction = reduction
        self.latent_dim = _latent_dim(reduction)

        self.frontend = AsymmetricDilatedFrontend()
        self.stb = STB()
        self.pre_scale_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )
        self.upsample = nn.ConvTranspose2d(
            CHANNELS,
            CHANNELS,
            4,
            stride=2,
            padding=1,
        )
        self.downsample = nn.Conv2d(
            CHANNELS,
            CHANNELS,
            4,
            stride=2,
            padding=1,
        )
        self.output_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )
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


class ConvBN(nn.Sequential):
    """Same-padded bias-free convolution followed by BatchNorm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        *,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        if isinstance(kernel_size, int):
            padding: int | tuple[int, int] = (
                dilation * (kernel_size - 1) // 2
            )
        else:
            padding = tuple(
                dilation * (size - 1) // 2
                for size in kernel_size
            )

        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )


class CRBlock(nn.Module):
    """Reduced-kernel multi-range residual refinement."""

    def __init__(self) -> None:
        super().__init__()
        self.path_a = nn.Sequential(
            ConvBN(2, 7, 3),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(7, 7, (1, 3)),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(7, 7, (3, 1)),
        )
        self.path_b = nn.Sequential(
            ConvBN(2, 7, (1, 5)),
            nn.LeakyReLU(0.3, inplace=True),
            ConvBN(7, 7, (5, 1)),
        )
        self.fusion = ConvBN(14, 2, 1)
        self.activation = nn.LeakyReLU(
            0.3,
            inplace=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            (
                self.path_a(x),
                self.path_b(x),
            ),
            dim=1,
        )
        features = self.activation(features)
        features = self.fusion(features)
        return self.activation(features + x)


class DCANetDecoder(nn.Module):
    """Reconstruct CSI with CNN refinement and a shared STB."""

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
            CHANNELS,
            CHANNELS,
            5,
            padding=2,
        )

        # This one STB object is intentionally invoked twice.
        self.stb = STB()

        self.first_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )
        self.upsample = nn.ConvTranspose2d(
            CHANNELS,
            CHANNELS,
            4,
            stride=2,
            padding=1,
        )
        self.downsample = nn.Conv2d(
            CHANNELS,
            CHANNELS,
            4,
            stride=2,
            padding=1,
        )
        self.second_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )
        self.reconstruction = nn.Sigmoid()

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if (
            latent.ndim != 2
            or latent.shape[1] != self.latent_dim
        ):
            raise ValueError(
                f"Expected latent tensor with shape "
                f"B×{self.latent_dim}."
            )

        expanded = self.expansion(latent).reshape(
            latent.shape[0],
            CHANNELS,
            SPATIAL_SIZE,
            SPATIAL_SIZE,
        )

        cnn_features = self.cnn_stem(expanded)
        transformer_features = self.transformer_entry(
            expanded
        )

        reconstructed = self.stb(
            transformer_features + cnn_features
        )
        reconstructed = self.first_norm(reconstructed)
        reconstructed = self.upsample(reconstructed)
        reconstructed = self.downsample(reconstructed)

        reconstructed = self.stb(
            reconstructed + cnn_features
        )
        reconstructed = self.second_norm(reconstructed)

        return self.reconstruction(reconstructed)


class DCANet(nn.Module):
    """Complete DCANet encoder-decoder."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()
        self.reduction = reduction
        self.latent_dim = _latent_dim(reduction)
        self.encoder = DCANetEncoder(reduction)
        self.decoder = DCANetDecoder(reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

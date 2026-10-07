"""ADCANet for massive-MIMO CSI compression and reconstruction.

ADCANet:
    Asymmetric-Dilated Convolution Attention Network.

The model combines:
1. An asymmetric-dilated convolutional frontend.
2. Explicit window-local self-attention.
3. Full-query global subsampled attention.
4. An asymmetric encoder-decoder autoencoder.

The LSA and GSA implementations follow the operational
description of spatially separable attention in the STNet paper.
"""

from __future__ import annotations

import torch
from torch import nn


SPATIAL_SIZE = 32
CHANNELS = 2
WINDOW_SIZE = 8
NUM_HEADS = 4
ATTENTION_DIM = 32

SUPPORTED_REDUCTIONS = (
    4,
    8,
    16,
    32,
    64,
)


def _check_feature_map(
    x: torch.Tensor,
) -> None:
    """Validate the ADCANet CSI tensor contract."""

    expected_shape = (
        CHANNELS,
        SPATIAL_SIZE,
        SPATIAL_SIZE,
    )

    if (
        x.ndim != 4
        or tuple(x.shape[1:]) != expected_shape
    ):
        raise ValueError(
            "Expected input shape B×2×32×32."
        )


def _latent_dimension(
    reduction: int,
) -> int:
    """Return the codeword dimension for a reduction ratio."""

    if reduction not in SUPPORTED_REDUCTIONS:
        raise ValueError(
            "reduction must be one of "
            f"{SUPPORTED_REDUCTIONS}."
        )

    input_dimension = (
        CHANNELS
        * SPATIAL_SIZE
        * SPATIAL_SIZE
    )

    return input_dimension // reduction


class ConvBN(nn.Sequential):
    """Same-padded convolution followed by BatchNorm2d."""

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
                dilation
                * (kernel_size - 1)
                // 2
            )
        else:
            padding = tuple(
                dilation
                * (size - 1)
                // 2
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
            nn.BatchNorm2d(
                out_channels,
            ),
        )


class AsymmetricDilatedFrontend(nn.Module):
    """Extract local, directional and dilated CSI features."""

    def __init__(self) -> None:
        super().__init__()

        self.main_branch = nn.Sequential(
            nn.Conv2d(
                CHANNELS,
                CHANNELS,
                kernel_size=5,
                padding=2,
            ),
            nn.PReLU(
                CHANNELS,
                init=0.3,
            ),
            ConvBN(
                CHANNELS,
                CHANNELS,
                kernel_size=(3, 1),
            ),
            nn.PReLU(
                CHANNELS,
                init=0.3,
            ),
            ConvBN(
                CHANNELS,
                CHANNELS,
                kernel_size=(1, 3),
            ),
            nn.PReLU(
                CHANNELS,
                init=0.3,
            ),
            ConvBN(
                CHANNELS,
                CHANNELS,
                kernel_size=3,
                dilation=2,
            ),
        )

        self.parallel_branch = nn.Conv2d(
            CHANNELS,
            32,
            kernel_size=1,
        )

        self.activation = nn.PReLU(
            34,
            init=0.3,
        )

        self.fusion = nn.Conv2d(
            34,
            CHANNELS,
            kernel_size=1,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        _check_feature_map(x)

        main_features = self.main_branch(x)
        parallel_features = self.parallel_branch(x)

        features = torch.cat(
            (
                main_features,
                parallel_features,
            ),
            dim=1,
        )

        features = self.activation(features)

        return self.fusion(features)


class LocalGroupedSelfAttention(nn.Module):
    """Paper-consistent locally grouped self-attention.

    Each 32×32 channel is explicitly partitioned into sixteen
    non-overlapping 8×8 windows. Q, K, V, attention and output
    projection are calculated independently inside each window.
    """

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()

        if SPATIAL_SIZE % WINDOW_SIZE != 0:
            raise ValueError(
                "SPATIAL_SIZE must be divisible "
                "by WINDOW_SIZE."
            )

        if WINDOW_SIZE % num_heads != 0:
            raise ValueError(
                "WINDOW_SIZE must be divisible "
                "by num_heads."
            )

        self.num_heads = num_heads
        self.window_size = WINDOW_SIZE
        self.head_dim = (
            self.window_size
            // self.num_heads
        )
        self.scale = self.head_dim ** -0.5

        # Applied after explicit 8×8 window extraction.
        self.qkv_projection = nn.Linear(
            self.window_size,
            3 * self.window_size,
            bias=qkv_bias,
        )

        # Applied independently to every 8×8 window.
        self.output_projection = nn.Linear(
            self.window_size,
            self.window_size,
            bias=True,
        )

    def partition_windows(
        self,
        x: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        int,
        int,
    ]:
        """Convert B×C×H×W into B×C×Nw×Ws×Ws."""

        batch, channels, height, width = x.shape

        if (
            height % self.window_size != 0
            or width % self.window_size != 0
        ):
            raise ValueError(
                "Feature-map dimensions must be "
                "divisible by window_size."
            )

        height_groups = (
            height // self.window_size
        )
        width_groups = (
            width // self.window_size
        )

        windows = x.reshape(
            batch,
            channels,
            height_groups,
            self.window_size,
            width_groups,
            self.window_size,
        )

        windows = windows.permute(
            0,
            1,
            2,
            4,
            3,
            5,
        ).contiguous()

        windows = windows.reshape(
            batch,
            channels,
            height_groups * width_groups,
            self.window_size,
            self.window_size,
        )

        return (
            windows,
            height_groups,
            width_groups,
        )

    def merge_windows(
        self,
        windows: torch.Tensor,
        height_groups: int,
        width_groups: int,
    ) -> torch.Tensor:
        """Convert B×C×Nw×Ws×Ws into B×C×H×W."""

        batch, channels = windows.shape[:2]

        windows = windows.reshape(
            batch,
            channels,
            height_groups,
            width_groups,
            self.window_size,
            self.window_size,
        )

        output = windows.permute(
            0,
            1,
            2,
            4,
            3,
            5,
        ).contiguous()

        return output.reshape(
            batch,
            channels,
            height_groups * self.window_size,
            width_groups * self.window_size,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        _check_feature_map(x)

        (
            windows,
            height_groups,
            width_groups,
        ) = self.partition_windows(x)

        batch, channels, total_windows = (
            windows.shape[:3]
        )

        # B×C×16×8×8
        # -> B×C×16×8×24
        qkv = self.qkv_projection(windows)

        # B×C×16×8×24
        # -> B×C×16×8×3×4×2
        qkv = qkv.reshape(
            batch,
            channels,
            total_windows,
            self.window_size,
            3,
            self.num_heads,
            self.head_dim,
        )

        # -> 3×B×C×16×4×8×2
        qkv = qkv.permute(
            4,
            0,
            1,
            2,
            5,
            3,
            6,
        )

        query, key, value = qkv.unbind(0)

        # Per head:
        # Q: 8×2
        # Kᵀ: 2×8
        # attention: 8×8
        attention = (
            query
            @ key.transpose(-2, -1)
        ) * self.scale

        attention = attention.softmax(
            dim=-1,
        )

        # B×C×16×4×8×8
        # @ B×C×16×4×8×2
        # -> B×C×16×4×8×2
        output = attention @ value

        # Concatenate the four heads:
        # B×C×16×4×8×2
        # -> B×C×16×8×4×2
        # -> B×C×16×8×8
        output = output.permute(
            0,
            1,
            2,
            4,
            3,
            5,
        ).contiguous()

        output = output.reshape(
            batch,
            channels,
            total_windows,
            self.window_size,
            self.window_size,
        )

        # The projection is still window-local.
        output = self.output_projection(
            output
        )

        return self.merge_windows(
            output,
            height_groups,
            width_groups,
        )


class GlobalSubsampledAttention(nn.Module):
    """Paper-consistent global subsampled attention.

    Full-resolution tokens provide queries. A stride-W
    convolution produces one global summary token per local
    window, and those summary tokens provide keys and values.
    """

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        embed_dim: int = ATTENTION_DIM,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                "embed_dim must be divisible "
                "by num_heads."
            )

        if SPATIAL_SIZE % WINDOW_SIZE != 0:
            raise ValueError(
                "SPATIAL_SIZE must be divisible "
                "by WINDOW_SIZE."
            )

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = (
            embed_dim // num_heads
        )
        self.window_size = WINDOW_SIZE
        self.scale = self.head_dim ** -0.5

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
            padding=0,
            bias=qkv_bias,
        )

        self.reduced_norm = nn.LayerNorm(
            embed_dim,
            eps=1e-6,
        )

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

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        _check_feature_map(x)

        batch, _, height, width = x.shape

        if (
            height % self.window_size != 0
            or width % self.window_size != 0
        ):
            raise ValueError(
                "Feature-map dimensions must be "
                "divisible by window_size."
            )

        query_tokens = height * width

        # Full-resolution queries:
        # B×2×32×32
        # -> B×32×32×32
        # -> B×4×1024×8
        query = self.query_projection(x)

        query = query.flatten(
            start_dim=2,
        ).transpose(1, 2)

        query = query.reshape(
            batch,
            query_tokens,
            self.num_heads,
            self.head_dim,
        ).permute(
            0,
            2,
            1,
            3,
        )

        # Subsampled global feature map:
        # B×2×32×32
        # -> B×32×4×4
        reduced = self.spatial_reduction(x)

        expected_reduced_height = (
            height // self.window_size
        )
        expected_reduced_width = (
            width // self.window_size
        )

        if tuple(reduced.shape[2:]) != (
            expected_reduced_height,
            expected_reduced_width,
        ):
            raise RuntimeError(
                "Spatial reduction produced "
                "an unexpected output shape."
            )

        global_tokens = (
            expected_reduced_height
            * expected_reduced_width
        )

        # B×32×4×4
        # -> B×16×32
        reduced = reduced.flatten(
            start_dim=2,
        ).transpose(1, 2)

        reduced = self.reduced_norm(
            reduced
        )

        # B×16×32
        # -> B×16×64
        key_value = (
            self.key_value_projection(
                reduced
            )
        )

        # -> 2×B×4×16×8
        key_value = key_value.reshape(
            batch,
            global_tokens,
            2,
            self.num_heads,
            self.head_dim,
        ).permute(
            2,
            0,
            3,
            1,
            4,
        )

        key, value = key_value.unbind(0)

        # B×4×1024×8
        # @ B×4×8×16
        # -> B×4×1024×16
        attention = (
            query
            @ key.transpose(-2, -1)
        ) * self.scale

        attention = attention.softmax(
            dim=-1,
        )

        # B×4×1024×16
        # @ B×4×16×8
        # -> B×4×1024×8
        output = attention @ value

        # -> B×32×32×32
        output = output.permute(
            0,
            2,
            1,
            3,
        ).reshape(
            batch,
            query_tokens,
            self.embed_dim,
        )

        output = output.transpose(
            1,
            2,
        ).reshape(
            batch,
            self.embed_dim,
            height,
            width,
        )

        # B×32×32×32
        # -> B×2×32×32
        return self.output_projection(
            output
        )


class SpatialMLP(nn.Module):
    """Width-preserving MLP used inside the transformer block."""

    def __init__(self) -> None:
        super().__init__()

        self.fc1 = nn.Linear(
            SPATIAL_SIZE,
            SPATIAL_SIZE,
        )

        self.activation = nn.GELU()

        self.fc2 = nn.Linear(
            SPATIAL_SIZE,
            SPATIAL_SIZE,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)

        return self.fc2(x)


class SpatialTransformerBlock(nn.Module):
    """Spatially separable transformer block.

    The residual/normalization wrapper is kept comparable to
    DCANet while LSA and GSA follow the STNet paper's described
    local-window and global-subsampling operations.
    """

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()

        self.local_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.local_attention = (
            LocalGroupedSelfAttention(
                num_heads=num_heads,
                qkv_bias=qkv_bias,
            )
        )

        self.local_mlp_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.local_mlp = SpatialMLP()

        self.global_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.global_attention = (
            GlobalSubsampledAttention(
                num_heads=num_heads,
                embed_dim=ATTENTION_DIM,
                qkv_bias=qkv_bias,
            )
        )

        self.global_mlp_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.global_mlp = SpatialMLP()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.local_attention(
            self.local_norm(x)
        )

        x = x + self.local_mlp(
            self.local_mlp_norm(x)
        )

        x = x + self.global_attention(
            self.global_norm(x)
        )

        return x + self.global_mlp(
            self.global_mlp_norm(x)
        )


class ADCANetEncoder(nn.Module):
    """Compress CSI using convolution and spatial attention."""

    def __init__(
        self,
        reduction: int = 16,
    ) -> None:
        super().__init__()

        self.reduction = reduction
        self.latent_dim = (
            _latent_dimension(reduction)
        )

        self.frontend = (
            AsymmetricDilatedFrontend()
        )

        self.stb = SpatialTransformerBlock()

        self.pre_scale_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.upsample = nn.ConvTranspose2d(
            CHANNELS,
            CHANNELS,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.downsample = nn.Conv2d(
            CHANNELS,
            CHANNELS,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.output_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.compression = nn.Linear(
            CHANNELS
            * SPATIAL_SIZE
            * SPATIAL_SIZE,
            self.latent_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        _check_feature_map(x)

        frontend_features = self.frontend(x)

        refined_features = self.stb(
            frontend_features
        )

        refined_features = (
            self.pre_scale_norm(
                refined_features
            )
        )

        refined_features = self.upsample(
            refined_features
        )

        refined_features = self.downsample(
            refined_features
        )

        encoded_features = self.output_norm(
            frontend_features
            + refined_features
        )

        return self.compression(
            encoded_features.flatten(
                start_dim=1
            )
        )


class CRBlock(nn.Module):
    """Multi-range residual convolutional refinement."""

    def __init__(self) -> None:
        super().__init__()

        self.path_a = nn.Sequential(
            ConvBN(
                CHANNELS,
                7,
                kernel_size=3,
            ),
            nn.LeakyReLU(
                0.3,
                inplace=True,
            ),
            ConvBN(
                7,
                7,
                kernel_size=(1, 3),
            ),
            nn.LeakyReLU(
                0.3,
                inplace=True,
            ),
            ConvBN(
                7,
                7,
                kernel_size=(3, 1),
            ),
        )

        self.path_b = nn.Sequential(
            ConvBN(
                CHANNELS,
                7,
                kernel_size=(1, 5),
            ),
            nn.LeakyReLU(
                0.3,
                inplace=True,
            ),
            ConvBN(
                7,
                7,
                kernel_size=(5, 1),
            ),
        )

        self.fusion = ConvBN(
            14,
            CHANNELS,
            kernel_size=1,
        )

        self.activation = nn.LeakyReLU(
            0.3,
            inplace=True,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            (
                self.path_a(x),
                self.path_b(x),
            ),
            dim=1,
        )

        features = self.activation(features)
        features = self.fusion(features)

        return self.activation(
            features + x
        )


class ADCANetDecoder(nn.Module):
    """Reconstruct CSI using CNN and attention refinement."""

    def __init__(
        self,
        reduction: int = 16,
    ) -> None:
        super().__init__()

        self.reduction = reduction
        self.latent_dim = (
            _latent_dimension(reduction)
        )

        self.expansion = nn.Linear(
            self.latent_dim,
            CHANNELS
            * SPATIAL_SIZE
            * SPATIAL_SIZE,
        )

        self.cnn_stem = nn.Sequential(
            ConvBN(
                CHANNELS,
                CHANNELS,
                kernel_size=5,
            ),
            nn.LeakyReLU(
                0.3,
                inplace=True,
            ),
            CRBlock(),
        )

        self.transformer_entry = nn.Conv2d(
            CHANNELS,
            CHANNELS,
            kernel_size=5,
            padding=2,
        )

        # One shared STB is intentionally invoked twice.
        self.stb = SpatialTransformerBlock()

        self.first_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.upsample = nn.ConvTranspose2d(
            CHANNELS,
            CHANNELS,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.downsample = nn.Conv2d(
            CHANNELS,
            CHANNELS,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.second_norm = nn.LayerNorm(
            SPATIAL_SIZE,
            eps=1e-6,
        )

        self.reconstruction = nn.Sigmoid()

    def forward(
        self,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        if (
            latent.ndim != 2
            or latent.shape[1]
            != self.latent_dim
        ):
            raise ValueError(
                "Expected latent tensor with shape "
                f"B×{self.latent_dim}."
            )

        expanded = self.expansion(
            latent
        ).reshape(
            latent.shape[0],
            CHANNELS,
            SPATIAL_SIZE,
            SPATIAL_SIZE,
        )

        cnn_features = self.cnn_stem(
            expanded
        )

        transformer_features = (
            self.transformer_entry(
                expanded
            )
        )

        reconstructed = self.stb(
            transformer_features
            + cnn_features
        )

        reconstructed = self.first_norm(
            reconstructed
        )

        reconstructed = self.upsample(
            reconstructed
        )

        reconstructed = self.downsample(
            reconstructed
        )

        reconstructed = self.stb(
            reconstructed
            + cnn_features
        )

        reconstructed = self.second_norm(
            reconstructed
        )

        return self.reconstruction(
            reconstructed
        )


class ADCANet(nn.Module):
    """Complete ADCANet encoder-decoder model."""

    def __init__(
        self,
        reduction: int = 16,
    ) -> None:
        super().__init__()

        self.reduction = reduction
        self.latent_dim = (
            _latent_dimension(reduction)
        )

        self.encoder = ADCANetEncoder(
            reduction
        )

        self.decoder = ADCANetDecoder(
            reduction
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        _check_feature_map(x)

        latent = self.encoder(x)

        return self.decoder(latent)

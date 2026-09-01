"""LiteCSI: lightweight hybrid CNN-attention CSI feedback."""

from __future__ import annotations

import torch
from torch import nn


SUPPORTED_REDUCTIONS = (4, 8, 16, 32, 64)


class ConvNormAct(nn.Sequential):
    """Convolution, GroupNorm, and channel-wise PReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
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
            nn.GroupNorm(4, out_channels),
            nn.PReLU(out_channels),
        )


class DepthwiseSeparableConv(nn.Sequential):
    """Depthwise spatial filtering followed by channel projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                3,
                padding=dilation,
                dilation=dilation,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.PReLU(out_channels),
        )


class LearnedDownsample(nn.Sequential):
    """Learned 2× depthwise-separable downsampling."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__(
            nn.Conv2d(
                channels,
                channels,
                3,
                stride=2,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(4, channels),
            nn.PReLU(channels),
        )


class LiteCSIEncoderFrontEnd(nn.Module):
    """Extract local and wider CSI structure at full resolution."""

    def __init__(self) -> None:
        super().__init__()

        self.stem = ConvNormAct(2, 16, 3, padding=1)
        self.local_branch = DepthwiseSeparableConv(16, 24, dilation=1)
        self.wide_branch = DepthwiseSeparableConv(16, 24, dilation=2)
        self.fusion = ConvNormAct(48, 32, 1)
        self.downsample = LearnedDownsample(32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        local = self.local_branch(x)
        wide = self.wide_branch(x)
        x = self.fusion(torch.cat((local, wide), dim=1))
        return self.downsample(x)


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of a feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class LocalWindowAttention(nn.Module):
    """Self-attention within non-overlapping spatial windows."""

    def __init__(
        self,
        channels: int = 32,
        heads: int = 4,
        window_size: int = 4,
    ) -> None:
        super().__init__()

        if channels % heads:
            raise ValueError("channels must be divisible by heads.")

        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.window_size = window_size
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.projection = nn.Conv2d(channels, channels, 1)

        table_size = (2 * window_size - 1) ** 2
        self.relative_position_bias = nn.Parameter(
            torch.zeros(table_size, heads)
        )

        coordinates = torch.stack(
            torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij",
            )
        ).flatten(1)

        relative = coordinates[:, :, None] - coordinates[:, None, :]
        relative = relative.permute(1, 2, 0)
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative[:, :, 0] *= 2 * window_size - 1

        self.register_buffer(
            "relative_position_index",
            relative.sum(dim=-1),
            persistent=False,
        )

    def _partition(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        window = self.window_size

        x = x.reshape(
            batch,
            channels,
            height // window,
            window,
            width // window,
            window,
        )
        x = x.permute(0, 2, 4, 3, 5, 1)
        return x.reshape(-1, window * window, channels)

    def _restore(
        self,
        windows: torch.Tensor,
        batch: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        window = self.window_size

        x = windows.reshape(
            batch,
            height // window,
            width // window,
            window,
            window,
            self.channels,
        )
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(batch, self.channels, height, width)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.window_size**2
        x = x.reshape(-1, tokens, self.heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape

        if channels != self.channels:
            raise ValueError(f"Expected {self.channels} channels.")
        if height % self.window_size or width % self.window_size:
            raise ValueError("Spatial dimensions must divide into windows.")

        query, key, value = self.qkv(x).chunk(3, dim=1)
        query = self._split_heads(self._partition(query))
        key = self._split_heads(self._partition(key))
        value = self._split_heads(self._partition(value))

        attention = (query @ key.transpose(-2, -1)) * self.scale
        bias = self.relative_position_bias[self.relative_position_index]
        attention = attention + bias.permute(2, 0, 1).unsqueeze(0)
        attention = attention.softmax(dim=-1)

        output = attention @ value
        output = output.transpose(1, 2).reshape(
            -1,
            self.window_size**2,
            channels,
        )
        output = self._restore(output, batch, height, width)
        return self.projection(output)


class GlobalSubsampledAttention(nn.Module):
    """Attend from all positions to a learned spatial summary."""

    def __init__(
        self,
        channels: int = 32,
        heads: int = 4,
        summary_stride: int = 4,
    ) -> None:
        super().__init__()

        if channels % heads:
            raise ValueError("channels must be divisible by heads.")

        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.summary_stride = summary_stride
        self.scale = self.head_dim**-0.5

        self.summary = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                summary_stride,
                stride=summary_stride,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.query = nn.Conv2d(channels, channels, 1)
        self.key_value = nn.Conv2d(channels, 2 * channels, 1)
        self.projection = nn.Conv2d(channels, channels, 1)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = x.reshape(
            batch,
            height * width,
            self.heads,
            self.head_dim,
        )
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape

        if channels != self.channels:
            raise ValueError(f"Expected {self.channels} channels.")
        if height % self.summary_stride or width % self.summary_stride:
            raise ValueError("Invalid spatial summary dimensions.")

        summary = self.summary(x)
        key, value = self.key_value(summary).chunk(2, dim=1)

        query = self._split_heads(self.query(x))
        key = self._split_heads(key)
        value = self._split_heads(value)

        attention = (query @ key.transpose(-2, -1)) * self.scale
        output = attention.softmax(dim=-1) @ value
        output = output.transpose(1, 2).reshape(
            batch,
            height,
            width,
            channels,
        )
        output = output.permute(0, 3, 1, 2)
        return self.projection(output)


class ConvolutionalFFN(nn.Sequential):
    """Pointwise expansion with depthwise spatial refinement."""

    def __init__(
        self,
        channels: int = 32,
        expansion: int = 2,
    ) -> None:
        hidden = channels * expansion

        super().__init__(
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(
                hidden,
                hidden,
                3,
                padding=1,
                groups=hidden,
            ),
            nn.Conv2d(hidden, channels, 1),
        )


class LiteSSA(nn.Module):
    """Local-global spatial attention with a convolutional FFN."""

    def __init__(
        self,
        channels: int = 32,
        heads: int = 4,
        window_size: int = 4,
        summary_stride: int = 4,
        ffn_expansion: int = 2,
    ) -> None:
        super().__init__()

        self.local_norm = LayerNorm2d(channels)
        self.local_attention = LocalWindowAttention(
            channels,
            heads,
            window_size,
        )
        self.global_norm = LayerNorm2d(channels)
        self.global_attention = GlobalSubsampledAttention(
            channels,
            heads,
            summary_stride,
        )
        self.ffn_norm = LayerNorm2d(channels)
        self.ffn = ConvolutionalFFN(channels, ffn_expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.local_attention(self.local_norm(x))
        x = x + self.global_attention(self.global_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class LiteCSIEncoder(nn.Module):
    """Compress CSI to the selected feedback dimension."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()

        if reduction not in SUPPORTED_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {SUPPORTED_REDUCTIONS}."
            )

        self.reduction = reduction
        self.latent_dim = 2048 // reduction

        self.front_end = LiteCSIEncoderFrontEnd()
        self.attention = LiteSSA()
        self.downsample = LearnedDownsample(32)
        self.compression = nn.Linear(2048, self.latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.front_end(x)
        x = self.attention(x)
        x = self.downsample(x)
        return self.compression(x.flatten(1))


class ConvBN(nn.Sequential):
    """Bias-free convolution followed by BatchNorm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        padding: int | tuple[int, int] = 0,
    ) -> None:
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


class FeatureCRBlock(nn.Module):
    """Multi-range residual refinement for decoder features."""

    def __init__(self) -> None:
        super().__init__()

        self.long_range = nn.Sequential(
            ConvBN(24, 8, 3, 1),
            nn.PReLU(8),
            ConvBN(8, 8, (1, 9), (0, 4)),
            nn.PReLU(8),
            ConvBN(8, 8, (9, 1), (4, 0)),
        )
        self.medium_range = nn.Sequential(
            ConvBN(24, 8, (1, 5), (0, 2)),
            nn.PReLU(8),
            ConvBN(8, 8, (5, 1), (2, 0)),
        )
        self.fusion = ConvBN(16, 24, 1)
        self.activation = nn.PReLU(24)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        long_range = self.long_range(x)
        medium_range = self.medium_range(x)
        features = torch.cat((long_range, medium_range), dim=1)
        return self.activation(x + self.fusion(features))


class DecoderContextBranch(nn.Module):
    """Lite-SSA decoder context at reduced spatial resolution."""

    def __init__(self) -> None:
        super().__init__()

        self.downsample = nn.Sequential(
            nn.Conv2d(
                24,
                24,
                3,
                stride=2,
                padding=1,
                groups=24,
                bias=False,
            ),
            nn.Conv2d(24, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.PReLU(32),
        )
        self.attention = LiteSSA()
        self.restore = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            ),
            nn.Conv2d(32, 24, 1, bias=False),
            nn.BatchNorm2d(24),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.attention(x)
        return self.restore(x)


class LiteCSIDecoder(nn.Module):
    """Reconstruct CSI using parallel CNN and Lite-SSA branches."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()

        if reduction not in SUPPORTED_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {SUPPORTED_REDUCTIONS}."
            )

        self.reduction = reduction
        self.latent_dim = 2048 // reduction

        self.expansion = nn.Linear(self.latent_dim, 2048)
        self.head = nn.Sequential(
            ConvBN(2, 24, 5, 2),
            nn.PReLU(24),
        )

        self.cnn_branch = FeatureCRBlock()
        self.context_branch = DecoderContextBranch()

        self.fusion = ConvBN(48, 24, 1)
        self.fusion_activation = nn.PReLU(24)
        self.refinement = FeatureCRBlock()

        self.reconstruction = nn.Sequential(
            nn.Conv2d(24, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent tensor with shape B×{self.latent_dim}."
            )

        batch = latent.shape[0]
        expanded = self.expansion(latent)
        expanded = expanded.reshape(batch, 2, 32, 32)

        head = self.head(expanded)
        cnn = self.cnn_branch(head)
        context = self.context_branch(head)

        fused = self.fusion(torch.cat((cnn, context), dim=1))
        fused = self.fusion_activation(head + fused)
        fused = self.refinement(fused)

        return self.reconstruction(fused)


def initialize_litecsi(module: nn.Module) -> None:
    """Initialize LiteCSI layers reproducibly."""

    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(
        module,
        (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm),
    ):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.PReLU):
        nn.init.constant_(module.weight, 0.25)


class LiteCSI(nn.Module):
    """Complete LiteCSI encoder-decoder."""

    def __init__(self, reduction: int = 16) -> None:
        super().__init__()

        if reduction not in SUPPORTED_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {SUPPORTED_REDUCTIONS}."
            )

        self.reduction = reduction
        self.latent_dim = 2048 // reduction
        self.encoder = LiteCSIEncoder(reduction)
        self.decoder = LiteCSIDecoder(reduction)

        self.apply(initialize_litecsi)

        for module in self.modules():
            if isinstance(module, LocalWindowAttention):
                nn.init.zeros_(module.relative_position_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

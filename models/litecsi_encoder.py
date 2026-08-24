"""Depthwise-separable multi-scale encoders for LiteCSI.

Planned components
------------------
DualScaleDepthwiseBlock
    Two depthwise-separable branches using dilation 1 and dilation 2,
    followed by 48-to-32 fusion and a 24-to-32 projected residual.

LiteCSIBaseEncoder
    Fixed 16-to-24-to-32 encoder without Lite-SSA.

LiteCSISSAEncoder
    The same encoder with one LiteSSA block after 48-to-32 fusion at
    feature shape (B, 32, 16, 16).

Frozen tensor sequence
----------------------
(B, 2, 32, 32)
    -> (B, 16, 32, 32)
    -> (B, 24, 16, 16)
    -> (B, 32, 16, 16)
    -> optional LiteSSA with unchanged shape
    -> (B, 32, 8, 8)
    -> (B, 2048)
    -> (B, M)

The encoder uses depthwise-separable convolutional operations arranged
as a dual-scale feature-extraction block.

No implementation is added until the class-level contracts and tests
are approved.
"""

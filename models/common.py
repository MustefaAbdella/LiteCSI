"""Shared low-level neural-network layers for LiteCSI.

Planned components
------------------
ConvGNAct
    Convolution followed by GroupNorm and channel-wise PReLU.

ConvBNPReLU
    Convolution followed by BatchNorm2d and channel-wise PReLU.

DepthwiseSeparableConv
    Depthwise spatial convolution followed by pointwise channel mixing.

Scope
-----
This module will contain only reusable low-level operations. Complete
encoder blocks, attention modules, decoders, quantizers, model
assembly, training logic, and configuration handling do not belong
in this file.

No implementation is added until the exact constructor and tensor
contracts are approved.
"""

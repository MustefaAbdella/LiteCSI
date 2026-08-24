"""Lite Spatially Separable Attention for the LiteCSI UE encoder.

Planned components
------------------
LocalSpatialAttention
    Non-overlapping 4 x 4 local-window attention at 16 x 16 resolution.

GlobalSubsampledAttention
    Global attention using 256 full-resolution query tokens and 16
    spatially sub-sampled key/value tokens.

ConvolutionalFFN
    Pointwise expansion, GELU, depthwise 3 x 3 convolution, and
    pointwise projection.

LiteSSA
    Sequential composition of local spatial attention, global
    sub-sampled attention, and the convolutional feed-forward network.

Frozen execution order
----------------------
F1 = F0 + LSA(LN1(F0))
F2 = F1 + GSA(LN2(F1))
F3 = F2 + FFN(LN3(F2))

GSA receives F1, and its sub-sampled key/value grid is generated from
the same normalized F1. All attention dropout is zero.

No implementation is added until the class-level contracts and tests
are approved.
"""

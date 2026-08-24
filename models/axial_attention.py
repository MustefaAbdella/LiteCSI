"""One-dimensional axial attention for GC-MSconv.

Planned components
------------------
RelativePositionBias1D
    Learned one-dimensional relative-position bias with table shape
    (63, 3) and registered index buffer shape (32, 32).

AxialAttention1D
    Pre-normalized attention over input sequences shaped
    (B_axis, 32, 24).

Frozen attention contract
-------------------------
Embedding dimension: 24.
Number of heads: 3.
Head dimension: 8.
Q, K, V projections: Linear(24, 24, bias=True).
Output projection: Linear(24, 24, bias=True).
LayerNorm normalized shape: 24.
Relative index: i - j + 31, with range 0 through 62.
Attention scale: 1 / sqrt(8).
Attention mask: none.
Dropout: zero.

The module receives an already arranged sequence. It does not decide
whether the sequence represents the angular or delay axis.

Angular and delay attention use separate AxialAttention1D instances
and must not share normalization, projections, or position biases.

The gamma_A and gamma_D residual scales belong to GCMSConvBlock, not
to AxialAttention1D.

No implementation is added until the class-level contracts and tests
are approved.
"""

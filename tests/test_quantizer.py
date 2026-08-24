"""Correctness tests for bounded latent and uniform quantization.

Required tests
--------------
TanhBottleneck output lies within [-1, 1].
The value -1 maps to index zero.
The value +1 maps to index 2**b - 1.
Out-of-range values are clipped.
Indices use an integer dtype and remain in the valid range.
Dequantized values lie on the expected uniform levels.
PTQ and QAT forward values agree at equal inputs and settings.
STE provides nonzero approximate identity gradients.
Serialization and deserialization exactly recover indices.
M=128 and b=4 produce exactly 512 bits and 64 bytes per sample.
Invalid bit depths, shapes, and indices are rejected.

No tests are implemented until quantizer interfaces are approved.
"""

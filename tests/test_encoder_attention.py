"""Shape and contract tests for the LiteCSI encoder and Lite-SSA.

Required encoder tests
----------------------
Stem output is (B, 16, 32, 32).
First downsampling output is (B, 24, 16, 16).
Both depthwise-separable branches preserve (B, 24, 16, 16).
Fusion output is (B, 32, 16, 16).
Second downsampling output is (B, 32, 8, 8).
Final latent output is (B, M).

Required Lite-SSA tests
-----------------------
Four-by-four windows partition and reverse exactly.
LSA relative index shape is (16, 16), with range 0 through 48.
GSA produces 16 sub-sampled key/value tokens.
GSA score shape is (B, 4, 256, 16).
GSA receives the LSA output and derives K/V from that same output.
Lite-SSA preserves (B, 32, 16, 16).
All configured dropout probabilities are zero.

No tests are implemented until model interfaces are approved.
"""

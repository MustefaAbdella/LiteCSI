"""Shape and architecture tests for CRNet and multi-scale decoders.

Required tests
--------------
Latent expansion maps (B, M) to (B, 2, 32, 32).
Each MSconv branch produces (B, 6, 32, 32).
Branch concatenation is (B, 24, 32, 32) in B1-B4 order.
Every branch convolution is followed by BN and channel PReLU.
Fusion is followed by BN but no PReLU.
MSConvBlock and GCMSConvBlock preserve (B, 2, 32, 32).
Angular and delay attention use different parameter objects.
Axial relative index range is 0 through 62.
gamma_A and gamma_D are separate scalars initialized to zero.
Zero gamma makes axial residual updates identity at initialization.
Final decoder output has no sigmoid, tanh, clipping, or extra layer.

No tests are implemented until decoder interfaces are approved.
"""

"""Multi-scale and global-context CSI reconstruction decoders.

Planned components
------------------
MSConvBranches
    Four frozen convolutional branches whose six-channel outputs are
    concatenated in the order B1, B2, B3, B4.

MSConvBlock
    Four-scale feature extraction, 24-to-2 fusion, BatchNorm, and
    residual addition without a terminal activation.

GCMSConvBlock
    Four-scale feature extraction followed sequentially by independent
    angular and delay attention before 24-to-2 residual fusion.

MSDecoder
    Latent expansion, 5 x 5 head, and two ordinary MSConvBlocks.

GCMSDecoder
    Latent expansion, 5 x 5 head, one GCMSConvBlock, and one ordinary
    MSConvBlock.

Frozen branch contract
----------------------
B1: 1 x 1 ConvBlock, 2 to 6 channels.
B2: 3 x 3 average pool followed by 1 x 1 ConvBlock, 2 to 6.
B3: 1 x 1 ConvBlock, 2 to 6, then 3 x 3 ConvBlock, 6 to 6.
B4: 1 x 1 ConvBlock, 2 to 6, then two 3 x 3 ConvBlocks, 6 to 6.

Every branch ConvBlock is Conv2d(bias=False), BatchNorm2d, then
channel-wise PReLU. Average pooling uses kernel 3, stride 1, padding 1,
and count_include_pad=False.

Fusion is Conv2d(24, 2, kernel_size=1, bias=False) followed by
BatchNorm2d(2). There is no PReLU before or after residual addition.

Frozen GC-MSconv contract
-------------------------
Angular attention operates on sequences shaped (B*H, W, 24).
Delay attention operates on sequences shaped (B*W, H, 24).
The two attention modules have independent parameters.
gamma_A and gamma_D are separate scalar parameters initialized to zero.

Frozen decoder contract
-----------------------
Input latent: (B, M).
Expansion: Linear(M, 2048, bias=True).
Reshape: (B, 2, 32, 32).
Head: 5 x 5 Conv 2 to 2, bias=False, BatchNorm2d, channel PReLU.
Output: identity return after the second decoder block.

Neither decoder has a terminal sigmoid, tanh, clipping operation, or
extra output convolution.

No implementation is added until the class-level contracts and tests
are approved.
"""

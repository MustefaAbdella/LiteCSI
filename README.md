# LiteCSI

LiteCSI is a research implementation of deep learning-based CSI
feedback for FDD massive MIMO. The project studies CSI reconstruction,
finite-bit feedback, and separate UE/BS computational cost using
preprocessed COST2100 indoor and outdoor channel tensors.

## Research objective

The project evaluates whether structured local-global processing can
improve CSI reconstruction while maintaining a defensible UE-side
accuracy-complexity trade-off.

The final proposed model combines:

- a fixed 16-to-24-to-32 depthwise multi-scale UE encoder;
- one Lite Spatially Separable Attention block at 16 x 16 resolution;
- a compressed latent CSI feedback vector;
- a BS-side Global-Context Multi-Scale Decoder;
- fixed-range uniform scalar quantization;
- post-training quantization and STE-based quantization-aware training.

The term lightweight is treated as an empirical claim. It must be
supported by measured encoder complexity and latency.

## System and tensor contract

The primary experimental setting is:

- FDD massive MIMO;
- 32-antenna BS uniform linear array;
- single-antenna UE;
- 1024 OFDM subcarriers in the original channel model;
- 32 retained delay components;
- COST2100 indoor and outdoor scenarios.

Established CsiNet/CRNet tensors are loaded as:

    (N, 2048) -> (N, 2, 32, 32)

The network tensor convention is:

    channel 0: real component
    channel 1: imaginary component
    height:    delay axis
    width:     angular axis

The downloaded tensors already contain cropped angular-delay CSI.
The primary data path must not apply another DFT, angular transform,
or delay crop.

## Final LiteCSI architecture

The frozen architecture is:

    standardized CSI: (B,2,32,32)
        -> 16-channel convolutional stem
        -> depthwise downsampling to (B,24,16,16)
        -> dual-scale depthwise branches
        -> 48-to-32 residual fusion
        -> Lite-SSA at (B,32,16,16)
        -> depthwise downsampling to (B,32,8,8)
        -> flatten to 2048
        -> Linear(2048,M)
        -> feedback latent
        -> Linear(M,2048)
        -> reshape to (B,2,32,32)
        -> 5x5 reconstruction head
        -> one GC-MSconv block
        -> one ordinary MSconv block
        -> linear standardized-CSI output

The decoder output has no terminal sigmoid or `tanh`.

Lite-SSA executes sequentially:

    local window attention
        -> global sub-sampled attention
        -> convolutional feed-forward network

All attention dropout is zero. Exact projection, normalization,
relative-position, residual, and decoder-branch contracts are frozen
in the final proposal and must be covered by unit tests.

## Controlled model variants

The controlled experimental sequence is:

1. `CRNet-Published`: reporting-only published-contract reproduction.
2. `CRNet-Control`: CRNet under the standardized-linear contract.
3. `LiteCSI-Base`: LiteCSI encoder without Lite-SSA and with the
   CRNet-Control decoder.
4. `LiteCSI-MS`: LiteCSI-Base encoder with two ordinary MSconv blocks.
5. `LiteCSI-GC-MS`: LiteCSI-Base encoder with one GC-MSconv followed
   by one ordinary MSconv.
6. `LiteCSI-SSA-GC-MS`: final Lite-SSA encoder and GC-MSDecoder.
7. `LiteCSI-PTQ`: final architecture with uniform PTQ.
8. `LiteCSI-QAT`: final architecture fine-tuned using STE.

Controlled comparisons must change only one principal factor at a time.

## Training and quantization stages

- Stage I-A: unbounded continuous latent training.
- Stage I-B: `tanh`-bounded continuous adaptation initialized from
  Stage I-A.
- Stage II-A: fixed-range uniform post-training quantization.
- Stage II-B: quantization-aware fine-tuning using an STE.

The initial finite-bit operating point is:

    M = 128
    compression ratio = 1/16
    bits per latent symbol = 4
    feedback payload = 128 x 4 = 512 bits
    quantizer support = [-1,1]

Feedback bits refer to serialized latent indices and exclude unmodeled
protocol headers and channel coding.

## Evaluation

The primary reconstruction metric is sample-wise NMSE, aggregated as:

    NMSE_dB = 10 log10(mean sample NMSE)

For controlled models, loss and NMSE are computed after inverse
standardization in the original stored, unstandardized, cropped
angular-delay tensor domain.

Complexity is reported separately for the UE encoder and BS decoder:

- trainable parameters;
- MACs;
- FLOPs under a stated convention;
- peak activation or memory usage;
- synchronized batch-1 latency;
- serialized model storage.

Indoor and outdoor results are reported separately.

## Current scope

The present project includes:

- CRNet-Published and CRNet-Control;
- controlled LiteCSI architecture progression;
- the five frozen ablations;
- continuous reconstruction experiments;
- fixed-range uniform scalar PTQ;
- STE-based QAT;
- exact feedback-bit accounting;
- NMSE and encoder/decoder complexity evaluation.

Future extensions include:

- CSI-estimation-noise training;
- feedback-bit-error and erasure robustness;
- entropy coding and variable-rate feedback;
- beamforming-aware objectives;
- mobility, hardware impairments, and environment adaptation.

## Reproducibility rules

Every reported experiment must record:

- Git commit and configuration;
- dataset, split, and normalization identifiers;
- random seed and model variant;
- compression ratio and quantizer settings;
- optimizer and learning-rate schedule;
- selected validation checkpoint;
- frozen test metrics;
- separate encoder and decoder complexity.

The test set must not be used for architecture selection, checkpoint
selection, or hyperparameter tuning.

## Repository status

Repository and Colab environment initialization are complete.
Configuration and dataset structures are being aligned with the frozen
proposal before model implementation begins.

Large datasets, checkpoints, generated results, credentials, and tokens
must never be committed to this repository.

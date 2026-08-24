# COST2100 Dataset Package

This package contains code used to load, validate, standardize, and
inverse-standardize the preprocessed COST2100 tensors used by
CsiNet, CRNet, and LiteCSI.

The actual dataset files are stored persistently in Google Drive and
must not be committed to Git.

## Persistent Colab data location

    /content/drive/MyDrive/LiteCSI/data/COST2100

Experiment configurations should identify dataset roots symbolically
or through runtime arguments. Personal credentials and absolute paths
must not be embedded in source code.

## Expected files

Indoor scenario:

    DATA_Htrainin.mat
    DATA_Hvalin.mat
    DATA_Htestin.mat

Outdoor scenario:

    DATA_Htrainout.mat
    DATA_Hvalout.mat
    DATA_Htestout.mat

Optional frequency-domain test files may include:

    DATA_HtestFin_all.mat
    DATA_HtestFout_all.mat

These optional files must be inspected separately before use because
the original CsiNet release may retain only a subset of frequency-domain
subcarriers for correlation evaluation.

## Stored representation

The primary MATLAB variable is expected to be named `HT`. It is commonly
stored with shape `(N, 2048)`, where `2048 = 2 x 32 x 32`.

The network-ready tensor is obtained using only:

    (N, 2048) -> (N, 2, 32, 32)

The channel dimension contains the stored real and imaginary components.

## Critical no-double-transform rule

The downloaded `HT` tensors already represent cropped angular-delay CSI.
The primary loader must not:

- apply another two-dimensional DFT;
- perform another angular transform;
- crop another 32 delay components;
- reinterpret the real/imaginary dimension as a spatial dimension.

The initial data route is:

    load HT -> validate -> reshape -> standardize

Any future raw COST2100 generation pipeline must be implemented and
validated separately.

## Normalization contract

For CRNet-Control and LiteCSI:

1. Compute one mean and standard deviation for each real/imaginary channel.
2. Use training samples only.
3. Reuse the training statistics for validation and test samples.
4. Do not apply per-sample energy normalization.
5. Inverse-standardize inside the graph before loss and metric calculation.

Expected statistic shapes:

    mean: (1, 2, 1, 1)
    std:  (1, 2, 1, 1)

CRNet-Published retains its original preprocessing and sigmoid-output
contract and remains a separately named reproduction route.

## Scenario isolation

Indoor and outdoor tensors must be loaded and normalized independently.
Their normalization statistics must have different identifiers.

## Git policy

Never commit:

- COST2100 `.mat` files;
- extracted dataset copies;
- standardized tensor caches;
- raw frequency-domain channel files;
- temporary Colab data copies;
- dataset credentials or download tokens.

<!-- BEGIN FROZEN LITECSI DATA CONTRACT -->

## Frozen LiteCSI tensor and evaluation contract

These rules apply to CRNet-Control and every LiteCSI variant.

### Tensor axes

Every network-ready sample must use:

    shape:     (2, 32, 32)
    channel 0: stored real component
    channel 1: stored imaginary component
    height H:  retained delay axis
    width W:   angular axis

A batch has shape `(B,2,32,32)`. The height and width axes must
not be silently transposed.

### Expected split sizes

For the established preprocessed COST2100 package, expect:

    training:   100,000 samples
    validation:  30,000 samples
    test:        20,000 samples

Validate these counts against the downloaded files. If they differ,
record the actual counts and dataset provenance before training.

The test split must not be used for training, normalization,
architecture selection, hyperparameter tuning, or checkpoint selection.

All controlled models must share the same split identifier.

### Normalization and evaluation domain

Compute channel-wise normalization statistics from training samples
only. Indoor and outdoor scenarios use separate statistics.

For CRNet-Control and LiteCSI, calculate the loss and final NMSE after
inverse standardization in the:

    original stored, unstandardized, cropped angular-delay tensor

This does not claim reconstruction of the uncropped 1024-subcarrier
frequency-domain channel.

### NMSE aggregation

For each sample, compute:

    NMSE_i = ||H_i - H_hat_i||_F^2 /
             (||H_i||_F^2 + 1e-12)

Report:

    NMSE_dB = 10 log10(mean_i NMSE_i)

Do not first convert each sample NMSE to dB and then average.

### Dataset provenance

Record the source, filename, variable name, file size, checksum,
sample count, stored shape, dtype, scenario, split identifier,
normalization identifier, and preprocessing state.

Dataset files and derived tensor caches must remain outside Git.

<!-- END FROZEN LITECSI DATA CONTRACT -->

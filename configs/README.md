# Experiment Configurations

This directory contains YAML configurations for LiteCSI experiments.
Training and evaluation settings must be supplied through configuration
files rather than being silently hard-coded in notebooks or scripts.

## Stage directories

- `crnet_published/`: reporting-only CRNet reproduction using the
  published preprocessing, loss, output, and training contract.
- `crnet_control/`: CRNet using the common standardized-linear contract.
- `litecsi_continuous/`: Stage I-A unbounded continuous experiments and
  controlled architecture variants.
- `litecsi_bounded/`: Stage I-B tanh-bounded adaptation initialized from
  a frozen Stage I-A checkpoint.
- `litecsi_ptq/`: Stage II-A fixed-range uniform post-training
  quantization evaluation.
- `litecsi_qat/`: Stage II-B fixed-range uniform STE-based
  quantization-aware fine-tuning.

The directories represent experiment stages. They do not imply separate
implementations of the same model components.

## Controlled model variants

Continuous configuration files select one of the following model names:

- `crnet_published`
- `crnet_control`
- `litecsi_base`
- `litecsi_ms`
- `litecsi_gc_ms`
- `litecsi_ssa_gc_ms`

Quantized experiments use:

- `litecsi_ptq`
- `litecsi_qat`

The controlled progression is:

    CRNet-Control
        -> LiteCSI-Base
        -> LiteCSI-MS
        -> LiteCSI-GC-MS
        -> LiteCSI-SSA-GC-MS

Each controlled comparison must change only one principal factor.
`CRNet-Published` remains separate and is not used inside controlled
architecture ablations.

## Naming convention

Continuous and bounded configurations:

    <scenario>_<model>_cr<denominator>_seed<seed>.yaml

Quantized configurations:

    <scenario>_<model>_cr<denominator>_b<bits>_seed<seed>.yaml

Examples:

    indoor_crnet_control_cr16_seed1.yaml
    indoor_litecsi_ssa_gc_ms_cr16_seed1.yaml
    indoor_litecsi_qat_cr16_b4_seed1.yaml

## Required configuration groups

Every configuration must contain explicit groups for:

- `experiment`: identifier, stage, scenario, seed, and output paths;
- `data`: dataset source, split identifier, tensor contract, and
  normalization-statistics identifier;
- `model`: model name, variant, compression ratio, latent dimension,
  encoder, attention, and decoder selections;
- `training`: loss, optimizer, scheduler, batch size, epoch count,
  checkpoint selection, and initialization checkpoint;
- `quantizer`: enabled state, mode, bit depth, clipping support, and STE
  settings when applicable;
- `evaluation`: NMSE and separated encoder/decoder complexity settings;
- `reproducibility`: Git commit, deterministic settings, and environment
  identifier.

## Frozen model contract

For the final `litecsi_ssa_gc_ms` variant, configurations must preserve:

- input shape `(B,2,32,32)`;
- 16-to-24-to-32 encoder widths;
- Lite-SSA at `(B,32,16,16)`;
- 4 x 4 local windows;
- 4 Lite-SSA heads with head dimension 8;
- zero attention dropout;
- second downsampling to `(B,32,8,8)`;
- `Linear(2048,M)` latent projection;
- one GC-MSconv followed by one ordinary MSconv;
- identity decoder output without terminal sigmoid or tanh.

Coding-level attention and decoder settings must match the final
proposal's frozen implementation contract. A configuration must not
silently override tensor dimensions, normalization placement, position
bias indexing, projection biases, or residual ordering.

## Training stages

The valid stages are:

- `continuous_unbounded`: Stage I-A;
- `continuous_bounded`: Stage I-B;
- `ptq`: Stage II-A;
- `qat`: Stage II-B.

Stage I-B must initialize from a Stage I-A checkpoint. PTQ and QAT must
initialize from the same bounded checkpoint for a controlled comparison.

## Quantization contract

The initial finite-bit operating point is:

    latent dimension M: 128
    compression ratio: 1/16
    bit depth b: 4
    fixed support: [-1,1]
    exact payload: M x b = 512 bits

PTQ and QAT at equal `M` and `b` must use the same quantizer levels,
clipping support, decoder, split, and bounded initialization.

## Evaluation contract

The primary reconstruction metric is sample-wise linear NMSE, reported
as `10*log10(mean sample NMSE)`. Loss, checkpoint selection, and final
NMSE use the common inverse-standardized stored angular-delay domain for
all controlled models.

Complexity reporting must separate the UE encoder and BS decoder:

- trainable parameters;
- MACs;
- FLOPs under the stated convention;
- peak activation or memory;
- synchronized batch-1 latency;
- serialized storage.

Cosine similarity and MRT are not required metrics in the current scope.

## Reproducibility and safety

Every final configuration must record:

- dataset, split, and normalization identifiers;
- model and stage names;
- compression ratio and latent dimension;
- optimizer, scheduler, batch size, epochs, and seed;
- initialization and selected checkpoint paths;
- quantizer mode, bits, support, and exact payload when applicable;
- result path and environment identifier.

Credentials, access tokens, secrets, and personal absolute paths must
never be stored in configuration files.

# Experiment Configurations

This directory contains YAML configurations for LiteCSI experiments.
Training and evaluation settings must be supplied through configuration
files rather than being silently hard-coded in notebooks or scripts.

## Directories

- `crnet_published/`: faithful reproduction of the published CRNet contract.
- `crnet_control/`: CRNet under the common standardized-linear contract.
- `litecsi_continuous/`: continuous-latent LiteCSI experiments.
- `litecsi_ptq/`: fixed-range uniform post-training quantization evaluations.
- `litecsi_qat/`: STE-based uniform quantization-aware training.

## Naming convention

Continuous configurations:

    <scenario>_cr<denominator>_seed<seed>.yaml

Quantized configurations:

    <scenario>_cr<denominator>_b<bits>_seed<seed>.yaml

Examples:

    indoor_cr16_seed1.yaml
    outdoor_cr16_seed1.yaml
    indoor_cr16_b4_seed1.yaml

## Required experiment information

Every final configuration must record:

- model name and variant;
- scenario and dataset paths;
- split and normalization identifiers;
- compression ratio and latent dimension;
- preprocessing and decoder-output contract;
- loss function;
- optimizer and scheduler;
- batch size and epoch count;
- random seed;
- quantizer mode, bit depth, and clipping range when applicable;
- checkpoint and result paths;
- evaluation metrics.

`CRNet-Published` configurations must remain separate from
`CRNet-Control` configurations because they use different preprocessing,
output, loss, and training contracts.

Credentials, secrets, access tokens, and personal absolute paths must never
be stored in configuration files.

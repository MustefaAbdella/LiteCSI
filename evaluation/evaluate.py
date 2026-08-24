"""Configuration-driven frozen-checkpoint evaluation entry point.

Frozen evaluation sequence
--------------------------
Load an approved configuration.
Load one frozen checkpoint.
Load the requested validation or test split.
Run reconstruction without gradient tracking.
Inverse-standardize prediction and target under one shared contract.
Accumulate sample-wise linear NMSE by sample count.
Convert the final mean linear NMSE to dB.
Report exact feedback bits for quantized models.
Run complexity and latency measurement only when requested.
Save machine-readable results and traceability metadata.

The evaluator must record the checkpoint, Git commit, model variant,
dataset, split, normalization identifier, scenario, compression
ratio, latent dimension, bit depth, seed, and environment.

The evaluator must not select checkpoints, tune hyperparameters,
change architecture, estimate normalization from test data, or
silently modify quantizer settings.

No implementation is added until its command interface is approved.
"""

"""Stage I-A unbounded continuous training entry point.

Frozen stage contract
---------------------
Build an approved continuous model from configuration.
Use no tanh bottleneck and no quantizer.
Train using inverse-standardized sample-wise linear NMSE.
Select the checkpoint with the lowest validation linear NMSE.
Never use the test split during training or checkpoint selection.

This file orchestrates approved modules but does not reimplement model,
dataset, loss, optimizer, or checkpoint internals.

No implementation is added until the command interface is approved.
"""

"""Stage I-B tanh-bounded continuous adaptation entry point.

Frozen stage contract
---------------------
Initialize from a frozen Stage I-A checkpoint.
Insert exactly one TanhBottleneck.
Use no rounding, integer indices, PTQ, or STE.
Fine-tune for the configured bounded-adaptation schedule.
Monitor latent distribution and saturation fraction.
Select by validation linear NMSE.

The resulting checkpoint is the shared initialization for PTQ and QAT.

No implementation is added until the command interface is approved.
"""

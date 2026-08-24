"""Controlled training objectives for CSI reconstruction.

Planned component
-----------------
PhysicalDomainNMSELoss
    Mean sample-wise NMSE computed after inverse standardization.

Frozen objective
----------------
For each sample i:

    NMSE_i = ||H_i - H_hat_i||_F^2 /
             (||H_i||_F^2 + 1e-12)

The batch loss is the arithmetic mean of linear NMSE_i values.
The loss must not average NMSE values after converting them to dB.

CRNet-Control and all LiteCSI variants use this sole controlled
objective. CRNet-Published retains its separate published contract.

No implementation is added until the loss interface and numerical
unit tests are approved.
"""

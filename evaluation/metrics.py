"""Canonical CSI reconstruction metrics.

Planned components
------------------
samplewise_nmse
    Returns one linear-scale NMSE value for each sample.

mean_linear_nmse
    Computes the arithmetic mean of sample-wise linear NMSE values.

nmse_db
    Converts the final mean linear NMSE to decibels.

Frozen metric contract
----------------------
For sample i:

    NMSE_i = ||H_i - H_hat_i||_F^2 /
             (||H_i||_F^2 + 1e-12)

Then:

    NMSE_linear = mean_i NMSE_i
    NMSE_dB = 10 * log10(NMSE_linear)

Do not convert individual sample values to dB before averaging.
Controlled evaluation occurs after inverse standardization in the
stored, unstandardized, cropped angular-delay tensor domain.

This module is the sole canonical numerical NMSE implementation.
The training loss must reuse samplewise_nmse rather than duplicate
the formula.

No implementation is added until numerical tests are approved.
"""

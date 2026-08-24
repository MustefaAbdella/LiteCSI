"""Numerical tests for the canonical NMSE implementation.

Required tests
--------------
Identical prediction produces zero linear NMSE within tolerance.
Zero prediction produces the expected sample-wise NMSE.
Scaled prediction matches a hand-calculated reference.
The epsilon protects zero-energy targets.
Batch aggregation is weighted by sample count.
NMSE dB is computed after averaging linear sample NMSE values.
Averaging per-sample dB values is explicitly rejected.
Training loss and evaluation use the same canonical function.

No tests are implemented until metric interfaces are approved.
"""

"""Minimal end-to-end training smoke tests.

Required tests
--------------
A small synthetic batch completes one forward pass.
The inverse-standardized NMSE loss is finite.
One backward pass produces finite encoder and decoder gradients.
One optimizer step changes at least one trainable parameter.
Validation executes without gradient tracking.
Continuous unbounded mode contains no tanh or quantizer.
Bounded mode contains exactly one TanhBottleneck.
QAT uses quantized forward values with nonzero encoder gradients.
The smoke test runs on CPU and optionally CUDA when available.

These tests verify execution correctness, not reconstruction quality.

No tests are implemented until training interfaces are approved.
"""

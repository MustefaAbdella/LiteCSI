"""Shared deterministic pytest fixtures.

Planned fixtures
----------------
Synthetic CSI batches shaped (B, 2, 32, 32).
Approved latent dimensions M in 512, 256, 128, 64, and 32.
Indoor and outdoor normalization statistics.
CPU device and optional CUDA device.
Fixed random seeds and deterministic generators.

Fixtures must use small synthetic tensors and must not require the
full COST2100 dataset.

No fixtures are implemented until interfaces are approved.
"""

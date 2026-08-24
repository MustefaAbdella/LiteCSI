"""Tests for COST2100 loading and preprocessing contracts.

Required tests
--------------
Network tensors have shape (N, 2, 32, 32).
Channel zero is real and channel one is imaginary.
Height is delay and width is angular.
Preprocessed HT tensors receive no second DFT or delay crop.
Normalization statistics use training data only.
Indoor and outdoor statistics remain separate.
Standardization followed by inverse standardization is a round trip.
Training, validation, and test partitions do not overlap.
Invalid shapes, dtypes, keys, NaNs, and infinities are rejected.

No tests are implemented until dataset interfaces are approved.
"""

"""Training-set channel-wise standardization for CSI tensors.

Statistics are computed from training samples only and separately for
the real and imaginary channels. Validation and test samples reuse the
training statistics.

The inverse operation must support PyTorch autograd so reconstruction
losses can be calculated in the original stored, unstandardized CSI
domain.
"""

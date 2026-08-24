"""Loader for the preprocessed CsiNet/CRNet COST2100 dataset.

The primary dataset route reads the MATLAB ``HT`` arrays and reshapes
network-ready samples to the PyTorch NCHW convention ``(N, 2, 32, 32)``.

The downloaded ``HT`` arrays are already transformed and cropped
angular-delay CSI. This module must not apply another DFT or delay crop.
Raw COST2100 generation, if added later, must use a separate module.
"""

"""Dataset-contract validation for preprocessed COST2100 tensors.

Validation covers required files and keys, sample dimensions, NCHW
shape, dtype, finite values, scenarios, sample counts, and summary
statistics.

This module also provides safeguards against accidentally applying the
angular-delay transformation or delay cropping more than once.
"""

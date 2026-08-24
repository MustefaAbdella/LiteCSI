"""Stage II-B uniform STE-QAT entry point.

Frozen stage contract
---------------------
Initialize from the frozen Stage I-B bounded checkpoint.
Use the fixed support [-1, 1].
Use the same uniform levels and dequantization rule as PTQ.
Use STE only for the backward approximation.
Keep quantized dequantization levels in the forward path.
Select the lowest quantized validation linear NMSE checkpoint.

The initial operating point is M=128 and b=4, corresponding to an
exact payload of 512 bits per CSI sample.

This module does not perform PTQ evaluation or test-set reporting.

No implementation is added until the command interface is approved.
"""

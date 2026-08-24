"""Fixed-range latent bounding and scalar quantization.

Planned components
------------------
QuantizerOutput
    Structured output containing the decoder latent, optional integer
    indices, bit depth, payload bits, and saturation fraction.

TanhBottleneck
    Stage I-B mapping z_b = tanh(z_pre), without quantization.

UniformScalarQuantizer
    Stage II-A fixed-range uniform PTQ with true integer indices.

STEUniformScalarQuantizer
    Stage II-B uniform QAT using a straight-through estimator.

Frozen quantization contract
----------------------------
Input latent shape: (B, M).
Fixed support: [-1, 1].
Number of levels: L = 2**b.
Step size: Delta = 2 / (L - 1).
Index range: 0 through L - 1.
Dequantization: z_hat = -1 + Delta * q.
Exact payload per CSI sample: M * b bits.

The payload does not include batch size, entropy coding, packet
headers, channel coding, or feedback-channel errors.

The STE forward path must equal the dequantized quantization levels.
Its backward path uses the approximate identity gradient:

    z_ste = z_b + (z_hat - z_b).detach()

PTQ and QAT must reuse the same index and dequantization equations.
The bounded tanh operation must occur exactly once.

No implementation is added until class-level interfaces and tests are
approved.
"""

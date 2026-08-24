"""Composable complete LiteCSI model.

Planned component
-----------------
LiteCSI
    Composes an approved encoder, bottleneck or quantizer, and decoder.

Frozen forward path
-------------------
z_pre = encoder(x)
quantizer_output = bottleneck(z_pre)
x_hat = decoder(quantizer_output.latent)

Default input shape: (B, 2, 32, 32).
Default output shape: (B, 2, 32, 32).

The default forward output is the reconstructed CSI tensor. An explicit
auxiliary-output mode may additionally expose z_pre, decoder latent,
integer indices, payload bits, and saturation fraction.

Stage I-A uses an identity bottleneck.
Stage I-B uses TanhBottleneck.
Stage II-A uses TanhBottleneck and UniformScalarQuantizer.
Stage II-B uses TanhBottleneck and STEUniformScalarQuantizer.

Auxiliary output must not alter the reconstruction path. The model
contains no dataset loading, loss calculation, optimizer, scheduler,
checkpoint selection, or configuration parsing.

No implementation is added until the composition interface and tests
are approved.
"""

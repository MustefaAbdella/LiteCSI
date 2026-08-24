"""Validated construction registry for CRNet and LiteCSI variants.

Planned public objects
----------------------
MODEL_NAMES
    Frozen collection of supported configuration model names.

validate_model_config
    Rejects unknown or contradictory architecture and quantizer fields.

build_model
    Constructs one approved model from a validated configuration.

Frozen model names
------------------
crnet_published
crnet_control
litecsi_base
litecsi_ms
litecsi_gc_ms
litecsi_ssa_gc_ms
litecsi_ptq
litecsi_qat

Approved compression mapping
----------------------------
M=512 corresponds to CR=1/4.
M=256 corresponds to CR=1/8.
M=128 corresponds to CR=1/16.
M=64 corresponds to CR=1/32.
M=32 corresponds to CR=1/64.

Validation requirements
-----------------------
The registry must validate the model name, latent dimension,
compression ratio, encoder, decoder, training stage, quantizer mode,
bit depth, and clipping support before constructing a model.

PTQ and QAT must use the final Lite-SSA encoder and GC-MSDecoder.
Continuous unbounded mode has no tanh or quantizer.
Continuous bounded mode has tanh but no quantizer.
Quantized modes require a bit depth and support exactly [-1, 1].

CRNetPublished and CRNetControl are constructed directly as explicit
CRNet classes. Other variants use the compositional LiteCSI class.

Architecture modules must never import this registry. The registry may
import architecture modules only at the final construction boundary.

No implementation is added until the configuration schema and
constructor tests are approved.
"""

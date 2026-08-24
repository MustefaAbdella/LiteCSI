"""CRNet reference and controlled baseline architectures.

Planned components
------------------
CRBlock
    Original CRNet reconstruction block implemented according to the
    selected paper and reference repository.

CRNetEncoder
    Original CRNet UE encoder mapping (B, 2, 32, 32) to (B, M).

CRNetDecoder
    Shared CRNet decoder backbone: latent expansion, 5 x 5 head, and
    two original CRBlocks.

CRNetPublished
    Reporting-only reproduction using the selected published
    preprocessing, loss, output, and training contract.

CRNetControl
    Controlled baseline using the shared standardized-linear data,
    output, loss, split, and evaluation contract.

Contract separation
-------------------
CRNet-Published and CRNet-Control may share architectural components,
but they must remain explicit complete-model classes. Published output
behavior must not silently enter CRNet-Control.

CRNet-Control returns unrestricted standardized CSI and therefore has
no terminal sigmoid or tanh.

This module must not contain Lite-SSA, MSconv, axial attention,
quantization, dataset loading, or training logic.

No implementation is added until the exact CRNet reference and
class-level tensor contracts are approved.
"""

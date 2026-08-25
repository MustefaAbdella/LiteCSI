"""Architecture tests for CRNet decoders and complete baselines."""

import pytest
import torch
from torch import nn

from models.crnet import (
    CRBlock,
    CRNetControl,
    CRNetDecoder,
    CRNetEncoder,
    CRNetPublished,
)


@pytest.mark.parametrize(
    ("reduction", "latent_dim"),
    [
        (4, 512),
        (8, 256),
        (16, 128),
        (32, 64),
        (64, 32),
    ],
)
def test_crnet_latent_and_reconstruction_shapes(
    reduction,
    latent_dim,
):
    encoder = CRNetEncoder(reduction=reduction).eval()
    decoder = CRNetDecoder(reduction=reduction).eval()

    source = torch.randn(2, 2, 32, 32)

    with torch.no_grad():
        latent = encoder(source)
        reconstruction = decoder(latent)

    assert latent.shape == (2, latent_dim)
    assert reconstruction.shape == (2, 2, 32, 32)
    assert encoder.fc.in_features == 2048
    assert encoder.fc.out_features == latent_dim
    assert decoder.fc.in_features == latent_dim
    assert decoder.fc.out_features == 2048


def test_crblock_preserves_shape():
    block = CRBlock().eval()
    source = torch.randn(2, 2, 32, 32)

    with torch.no_grad():
        output = block(source)

    assert output.shape == source.shape


def test_crblock_branch_dimensions():
    block = CRBlock()

    assert block.path1.conv3x3.conv.in_channels == 2
    assert block.path1.conv3x3.conv.out_channels == 7
    assert block.path1.conv3x3.conv.kernel_size == (3, 3)

    assert block.path1.conv1x9.conv.kernel_size == (1, 9)
    assert block.path1.conv9x1.conv.kernel_size == (9, 1)

    assert block.path2.conv1x5.conv.kernel_size == (1, 5)
    assert block.path2.conv5x1.conv.kernel_size == (5, 1)

    assert block.conv1x1.conv.in_channels == 14
    assert block.conv1x1.conv.out_channels == 2
    assert block.conv1x1.conv.kernel_size == (1, 1)


def test_encoder_multi_resolution_dimensions():
    encoder = CRNetEncoder(reduction=16)

    assert encoder.path1.conv3x3_bn.conv.in_channels == 2
    assert encoder.path1.conv3x3_bn.conv.out_channels == 2
    assert encoder.path1.conv1x9_bn.conv.kernel_size == (1, 9)
    assert encoder.path1.conv9x1_bn.conv.kernel_size == (9, 1)

    assert encoder.path2.conv.in_channels == 2
    assert encoder.path2.conv.out_channels == 2
    assert encoder.path2.conv.kernel_size == (3, 3)

    assert encoder.fusion.conv1x1_bn.conv.in_channels == 4
    assert encoder.fusion.conv1x1_bn.conv.out_channels == 2


def test_published_and_control_output_contracts():
    published = CRNetPublished(reduction=16).eval()
    control = CRNetControl(reduction=16).eval()

    source = torch.randn(2, 2, 32, 32)

    with torch.no_grad():
        published_output = published(source)
        control_output = control(source)

    assert published_output.shape == source.shape
    assert control_output.shape == source.shape

    assert torch.all(published_output >= 0.0)
    assert torch.all(published_output <= 1.0)

    assert any(
        isinstance(module, nn.Sigmoid)
        for module in published.modules()
    )

    assert not any(
        isinstance(module, (nn.Sigmoid, nn.Tanh))
        for module in control.modules()
    )


def test_crnet_initialization_contract():
    model = CRNetControl(reduction=16)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            assert module.bias is None

        if isinstance(module, nn.BatchNorm2d):
            assert torch.equal(
                module.weight,
                torch.ones_like(module.weight),
            )
            assert torch.equal(
                module.bias,
                torch.zeros_like(module.bias),
            )


def test_invalid_reduction_is_rejected():
    with pytest.raises(ValueError):
        CRNetControl(reduction=3)

import pytest
import torch

from models.adcanet import (
    ADCANet,
    ADCANetDecoder,
    ADCANetEncoder,
    GlobalSubsampledAttention,
    LocalGroupedSelfAttention,
)


def test_local_attention_window_contract():
    attention = LocalGroupedSelfAttention()

    assert attention.window_size == 8
    assert attention.num_heads == 4
    assert attention.head_dim == 2
    assert attention.scale == 2 ** -0.5

    assert (
        attention.qkv_projection.in_features
        == 8
    )
    assert (
        attention.qkv_projection.out_features
        == 24
    )

    assert (
        attention.output_projection.in_features
        == 8
    )
    assert (
        attention.output_projection.out_features
        == 8
    )


def test_local_attention_window_isolation():
    torch.manual_seed(1)

    attention = (
        LocalGroupedSelfAttention()
        .eval()
    )

    reference = torch.zeros(
        1,
        2,
        32,
        32,
    )

    modified = reference.clone()
    modified[:, :, 0:8, 0:8] = 1.0

    with torch.inference_mode():
        reference_output = attention(
            reference
        )
        modified_output = attention(
            modified
        )

    difference = (
        modified_output
        - reference_output
    ).abs()

    assert (
        difference[:, :, 0:8, 0:8]
        .max()
        .item()
        > 0
    )

    outside_mask = torch.ones_like(
        difference,
        dtype=torch.bool,
    )
    outside_mask[:, :, 0:8, 0:8] = False

    assert (
        difference[outside_mask]
        .max()
        .item()
        == 0
    )


def test_global_attention_contract():
    torch.manual_seed(1)

    attention = (
        GlobalSubsampledAttention()
        .eval()
    )

    source = torch.randn(
        2,
        2,
        32,
        32,
    )

    with torch.inference_mode():
        reduced = (
            attention.spatial_reduction(
                source
            )
        )
        output = attention(source)

    assert reduced.shape == (
        2,
        32,
        4,
        4,
    )
    assert output.shape == source.shape

    assert attention.num_heads == 4
    assert attention.embed_dim == 32
    assert attention.head_dim == 8

    assert (
        attention
        .query_projection
        .kernel_size
        == (1, 1)
    )

    assert (
        attention
        .spatial_reduction
        .kernel_size
        == (8, 8)
    )

    assert (
        attention
        .spatial_reduction
        .stride
        == (8, 8)
    )

    assert (
        attention
        .key_value_projection
        .in_features
        == 32
    )

    assert (
        attention
        .key_value_projection
        .out_features
        == 64
    )


@pytest.mark.parametrize(
    ("reduction", "latent_dimension"),
    [
        (4, 512),
        (8, 256),
        (16, 128),
        (32, 64),
        (64, 32),
    ],
)
def test_adcanet_reduction_contract(
    reduction,
    latent_dimension,
):
    torch.manual_seed(1)

    model = ADCANet(
        reduction=reduction,
    ).eval()

    source = torch.rand(
        1,
        2,
        32,
        32,
    )

    with torch.inference_mode():
        latent = model.encoder(source)
        output = model.decoder(latent)

    assert model.reduction == reduction
    assert model.latent_dim == latent_dimension
    assert latent.shape == (
        1,
        latent_dimension,
    )
    assert output.shape == source.shape
    assert torch.isfinite(latent).all()
    assert torch.isfinite(output).all()
    assert output.min() >= 0
    assert output.max() <= 1


def test_adcanet_complete_backward():
    torch.manual_seed(1)

    model = ADCANet(
        reduction=16,
    )

    source = torch.rand(
        2,
        2,
        32,
        32,
        requires_grad=True,
    )

    output = model(source)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)

    assert source.grad is not None
    assert torch.isfinite(source.grad).all()

    assert (
        model.encoder
        .stb
        .local_attention
        .qkv_projection
        .weight
        .grad
        is not None
    )

    assert (
        model.encoder
        .stb
        .global_attention
        .key_value_projection
        .weight
        .grad
        is not None
    )

    assert (
        model.encoder
        .compression
        .weight
        .grad
        is not None
    )

    assert (
        model.decoder
        .expansion
        .weight
        .grad
        is not None
    )

    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) == 550_875


def test_adcanet_encoder_decoder_types():
    model = ADCANet(
        reduction=16,
    )

    assert isinstance(
        model.encoder,
        ADCANetEncoder,
    )

    assert isinstance(
        model.decoder,
        ADCANetDecoder,
    )


def test_adcanet_package_export():
    from models import (
        ADCANet as ExportedADCANet,
    )

    assert ExportedADCANet is ADCANet


def test_adcanet_training_configuration():
    from train_adcanet import (
        learning_rate,
        resolve_configuration,
    )

    configuration = (
        resolve_configuration()
    )

    assert configuration == {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
        "adam_eps": 1e-8,
        "initialization": "xavier_uniform",
    }

    assert learning_rate(
        1,
        2500,
        2e-3,
        5e-5,
        30,
    ) == 5e-5

    assert learning_rate(
        30,
        2500,
        2e-3,
        5e-5,
        30,
    ) == 2e-3

    assert abs(
        learning_rate(
            2500,
            2500,
            2e-3,
            5e-5,
            30,
        )
        - 5e-5
    ) < 1e-15

import pytest
import torch

from models.dcanet import DCANetDecoder
from models.dcanet_baseline2 import (
    Baseline2Frontend,
    DCANetBaseline2,
)


def test_baseline2_frontend_configuration():
    frontend = Baseline2Frontend()

    head = frontend.main_branch[0]
    head_activation = frontend.main_branch[1]
    vertical = frontend.main_branch[2]
    vertical_activation = frontend.main_branch[3]
    horizontal = frontend.main_branch[4]
    horizontal_activation = frontend.main_branch[5]
    dilated = frontend.main_branch[6]

    assert len(frontend.main_branch) == 7

    assert head.kernel_size == (5, 5)
    assert head.padding == (2, 2)

    assert vertical.kernel_size == (3, 1)
    assert vertical.padding == (1, 0)

    assert horizontal.kernel_size == (1, 3)
    assert horizontal.padding == (0, 1)

    assert dilated.kernel_size == (3, 3)
    assert dilated.padding == (2, 2)
    assert dilated.dilation == (2, 2)

    for activation in (
        head_activation,
        vertical_activation,
        horizontal_activation,
    ):
        assert isinstance(activation, torch.nn.PReLU)
        assert activation.num_parameters == 2
        torch.testing.assert_close(
            activation.weight,
            torch.full((2,), 0.3),
        )

    convolutions = [
        head,
        vertical,
        horizontal,
        dilated,
        frontend.parallel_branch,
        frontend.fusion,
    ]

    assert all(
        convolution.bias is not None
        for convolution in convolutions
    )
    assert not any(
        isinstance(module, torch.nn.BatchNorm2d)
        for module in frontend.modules()
    )
    assert frontend.parallel_branch.out_channels == 32
    assert frontend.activation.num_parameters == 34
    assert frontend.fusion.in_channels == 34
    assert frontend.fusion.out_channels == 2
    assert sum(
        parameter.numel()
        for parameter in frontend.parameters()
    ) == 374


@pytest.mark.parametrize(
    ("reduction", "latent_dim", "parameters"),
    [
        (8, 256, 1_083_157),
        (16, 128, 558_741),
        (32, 64, 296_533),
    ],
)
def test_baseline2_complete_model_contract(
    reduction,
    latent_dim,
    parameters,
):
    torch.manual_seed(1)
    model = DCANetBaseline2(reduction).eval()
    source = torch.rand(2, 2, 32, 32)

    with torch.inference_mode():
        latent = model.encoder(source)
        output = model.decoder(latent)

    assert model.reduction == reduction
    assert model.latent_dim == latent_dim
    assert latent.shape == (2, latent_dim)
    assert output.shape == source.shape
    assert torch.isfinite(latent).all()
    assert torch.isfinite(output).all()
    assert output.min() >= 0
    assert output.max() <= 1
    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) == parameters

    assert isinstance(model.decoder, DCANetDecoder)


def test_baseline2_backward():
    torch.manual_seed(1)
    model = DCANetBaseline2(16)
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

    assert torch.isfinite(loss)
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()
    assert (
        model.encoder.frontend.main_branch[0]
        .weight.grad
        is not None
    )
    assert (
        model.encoder.frontend.main_branch[2]
        .weight.grad
        is not None
    )
    assert (
        model.encoder.frontend.main_branch[4]
        .weight.grad
        is not None
    )
    assert (
        model.encoder.frontend.main_branch[6]
        .weight.grad
        is not None
    )


def test_baseline2_training_registry_and_profile():
    from models import DCANetBaseline2 as ExportedModel
    from train import MODELS, training_configuration

    assert ExportedModel is DCANetBaseline2

    model_class, checkpoint_model = MODELS[
        "dcanet_baseline2"
    ]
    assert model_class is DCANetBaseline2
    assert checkpoint_model == "dcanet_baseline2"

    assert training_configuration(
        "dcanet_baseline2"
    ) == {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
    }

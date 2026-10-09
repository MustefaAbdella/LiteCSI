import torch

from models.adcanet import ADCANet, STNetFrontend
from models.dcanet import DCANet


def test_stnet_frontend_contract():
    frontend = STNetFrontend()

    assert len(frontend) == 2
    assert isinstance(frontend[0], torch.nn.Conv2d)
    assert isinstance(frontend[1], torch.nn.Conv2d)

    assert frontend[0].in_channels == 2
    assert frontend[0].out_channels == 16
    assert frontend[0].kernel_size == (1, 1)
    assert frontend[0].stride == (1, 1)

    assert frontend[1].in_channels == 16
    assert frontend[1].out_channels == 2
    assert frontend[1].kernel_size == (5, 5)
    assert frontend[1].stride == (1, 1)
    assert frontend[1].padding == (2, 2)

    assert not any(
        isinstance(
            module,
            (
                torch.nn.BatchNorm2d,
                torch.nn.PReLU,
                torch.nn.ReLU,
                torch.nn.GELU,
            ),
        )
        for module in frontend.modules()
    )


def test_parameterized_body_matches_dcanet():
    model = ADCANet(reduction=16)
    reference = DCANet(reduction=16)

    model_contract = {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
        if not name.startswith("encoder.frontend.")
    }

    reference_contract = {
        name: tuple(parameter.shape)
        for name, parameter in reference.named_parameters()
        if not name.startswith("encoder.frontend.")
    }

    assert model_contract == reference_contract
    assert type(model.encoder.stb) is type(reference.encoder.stb)
    assert type(model.decoder) is type(reference.decoder)


def test_encoder_residual_uses_raw_input():
    torch.manual_seed(1)

    encoder = ADCANet(reduction=16).encoder.eval()

    torch.nn.init.zeros_(encoder.upsample.weight)
    torch.nn.init.zeros_(encoder.upsample.bias)
    torch.nn.init.zeros_(encoder.downsample.weight)
    torch.nn.init.zeros_(encoder.downsample.bias)

    captured = {}

    def capture_norm_input(module, inputs):
        del module
        captured["value"] = inputs[0].detach().clone()

    handle = encoder.output_norm.register_forward_pre_hook(
        capture_norm_input
    )

    source = torch.rand(1, 2, 32, 32)

    with torch.inference_mode():
        encoder(source)

    handle.remove()

    assert torch.equal(captured["value"], source)


def test_adcanet_shapes_and_backward():
    torch.manual_seed(1)

    model = ADCANet(reduction=16)
    source = torch.rand(
        2,
        2,
        32,
        32,
        requires_grad=True,
    )

    latent = model.encoder(source)
    output = model.decoder(latent)
    loss = output.square().mean()
    loss.backward()

    assert latent.shape == (2, 128)
    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()


def test_adcanet_parameter_count():
    model = ADCANet(reduction=16)

    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) == 559_217


def test_adcanet_package_export():
    from models import ADCANet as ExportedADCANet

    assert ExportedADCANet is ADCANet


def test_adcanet_training_configuration():
    from train_adcanet import (
        learning_rate,
        resolve_configuration,
    )

    configuration = resolve_configuration()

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

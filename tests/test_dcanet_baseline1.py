import torch

from models.dcanet_baseline1 import (
    DCANetBaseline1,
    GlobalAttention,
    STB,
)


def test_global_attention_token_contract_and_backward():
    torch.manual_seed(1)
    module = GlobalAttention()
    source = torch.randn(
        2, 2, 32, 32, requires_grad=True
    )
    shapes = {}

    def capture(name):
        def hook(_module, _inputs, output):
            shapes[name] = output.shape
        return hook

    handles = [
        module.query_projection.register_forward_hook(
            capture("query_projection")
        ),
        module.spatial_reduction.register_forward_hook(
            capture("spatial_reduction")
        ),
        module.key_value_projection.register_forward_hook(
            capture("key_value_projection")
        ),
        module.output_projection.register_forward_hook(
            capture("output_projection")
        ),
    ]

    try:
        output = module(source)
    finally:
        for handle in handles:
            handle.remove()

    loss = output.square().mean()
    loss.backward()

    assert shapes == {
        "query_projection": torch.Size([2, 32, 32, 32]),
        "spatial_reduction": torch.Size([2, 32, 4, 4]),
        "key_value_projection": torch.Size([2, 16, 64]),
        "output_projection": torch.Size([2, 2, 32, 32]),
    }
    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()

    for projection in (
        module.query_projection,
        module.spatial_reduction,
        module.key_value_projection,
        module.output_projection,
    ):
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()


def test_global_attention_configuration():
    module = GlobalAttention()

    assert module.num_heads == 4
    assert module.embed_dim == 32
    assert module.head_dim == 8
    assert module.window_size == 8
    assert module.scale == 8**-0.5
    assert module.query_projection.kernel_size == (1, 1)
    assert module.spatial_reduction.kernel_size == (8, 8)
    assert module.spatial_reduction.stride == (8, 8)
    assert module.norm.normalized_shape == (32,)
    assert module.norm.eps == 1e-6
    assert module.key_value_projection.in_features == 32
    assert module.key_value_projection.out_features == 64
    assert module.output_projection.in_channels == 32
    assert module.output_projection.out_channels == 2


def test_baseline_frontend_checkpoint_contract():
    frontend = DCANetBaseline1(16).encoder.frontend

    assert len(frontend.main_branch) == 3
    assert frontend.main_branch[0].kernel_size == (3, 1)
    assert frontend.main_branch[1].kernel_size == (1, 3)
    assert frontend.main_branch[2].kernel_size == (3, 3)
    assert frontend.main_branch[2].dilation == (2, 2)
    assert frontend.parallel_branch.out_channels == 32
    assert frontend.activation.num_parameters == 34
    assert sum(
        parameter.numel()
        for parameter in frontend.parameters()
    ) == 266


def test_complete_model_contract_and_parameter_count():
    torch.manual_seed(1)
    model = DCANetBaseline1(16).eval()
    source = torch.rand(2, 2, 32, 32)

    with torch.inference_mode():
        latent = model.encoder(source)
        output = model.decoder(latent)

    assert latent.shape == (2, 128)
    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert output.min() >= 0
    assert output.max() <= 1
    assert sum(p.numel() for p in model.parameters()) == 558_633
    assert sum(
        p.numel() for p in model.encoder.parameters()
    ) == 277_968
    assert sum(
        p.numel() for p in model.decoder.parameters()
    ) == 280_665


def test_decoder_reuses_one_stb_twice():
    model = DCANetBaseline1(16).eval()
    blocks = [
        module
        for module in model.decoder.modules()
        if isinstance(module, STB)
    ]
    calls = []
    handle = model.decoder.stb.register_forward_hook(
        lambda _module, _inputs, output: calls.append(output.shape)
    )

    try:
        with torch.inference_mode():
            model.decoder(torch.randn(1, 128))
    finally:
        handle.remove()

    assert blocks == [model.decoder.stb]
    assert calls == [
        torch.Size([1, 2, 32, 32]),
        torch.Size([1, 2, 32, 32]),
    ]


def test_training_registry_and_profile():
    from train import MODELS, training_configuration

    model_class, checkpoint_model = MODELS["dcanet_baseline1"]
    assert model_class is DCANetBaseline1
    assert checkpoint_model == "dcanet_baseline1"
    assert training_configuration("dcanet_baseline1") == {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
    }

import pytest
import torch

from models.dcanet import (
    AsymmetricDilatedFrontend,
    ConvBN,
    CRBlock,
    DCANet,
    DCANetDecoder,
    DCANetEncoder,
    GlobalAttention,
    LocalAttention,
    MLP,
    STB,
)


def reference_local_attention(module, x):
    batch, channels, height, width = x.shape
    window = module.window_size
    height_groups = height // window
    width_groups = width // window
    total_groups = height_groups * width_groups

    grouped = x.reshape(
        batch,
        channels,
        height_groups,
        window,
        width,
    )

    qkv = module.qkv(grouped)
    qkv = qkv.reshape(
        batch,
        channels,
        total_groups,
        -1,
        3,
        module.num_heads,
        window // module.num_heads,
    )
    qkv = qkv.permute(
        4,
        0,
        1,
        2,
        5,
        3,
        6,
    )

    query, key, value = qkv[0], qkv[1], qkv[2]

    attention = (
        query @ key.transpose(-2, -1)
    ) * module.scale
    attention = attention.softmax(dim=-1)

    output = attention @ value
    output = output.transpose(2, 3).reshape(
        batch,
        height_groups,
        width_groups,
        window,
        window,
        channels,
    )
    output = output.transpose(2, 3).reshape(
        batch,
        channels,
        height,
        width,
    )

    return module.proj(output)


def reference_global_attention(module, x):
    batch, _, height, width = x.shape
    query_tokens = height * width

    query = module.query_projection(x)
    query = query.flatten(2).transpose(1, 2)
    query = query.reshape(
        batch,
        query_tokens,
        module.num_heads,
        module.head_dim,
    ).permute(0, 2, 1, 3)

    reduced = module.spatial_reduction(x)
    global_tokens = reduced.shape[2] * reduced.shape[3]
    reduced = reduced.flatten(2).transpose(1, 2)
    reduced = module.norm(reduced)

    key_value = module.key_value_projection(reduced)
    key_value = key_value.reshape(
        batch,
        global_tokens,
        2,
        module.num_heads,
        module.head_dim,
    ).permute(2, 0, 3, 1, 4)
    key, value = key_value.unbind(0)

    attention = (
        query @ key.transpose(-2, -1)
    ) * module.scale
    attention = attention.softmax(dim=-1)
    output = attention @ value

    output = output.permute(0, 2, 1, 3).reshape(
        batch,
        query_tokens,
        module.embed_dim,
    )
    output = output.transpose(1, 2).reshape(
        batch,
        module.embed_dim,
        height,
        width,
    )
    return module.output_projection(output)


def test_local_attention_reference_equivalence():
    torch.manual_seed(1)

    module = LocalAttention().eval()
    source = torch.randn(2, 2, 32, 32)

    with torch.inference_mode():
        actual = module(source)
        expected = reference_local_attention(
            module,
            source,
        )

    assert actual.shape == source.shape
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
    )


def test_global_attention_reference_equivalence():
    torch.manual_seed(1)

    module = GlobalAttention().eval()
    source = torch.randn(2, 2, 32, 32)

    with torch.inference_mode():
        actual = module(source)
        expected = reference_global_attention(
            module,
            source,
        )

    assert actual.shape == source.shape
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
    )


def test_stb_contract_and_backward():
    torch.manual_seed(1)

    source = torch.randn(
        2,
        2,
        32,
        32,
        requires_grad=True,
    )
    block = STB()

    output = block(source)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()

    assert sum(
        parameter.numel()
        for parameter in block.parameters()
    ) == 15_170

    assert block.norm1.normalized_shape == (32,)
    assert block.norm1.eps == 1e-6
    assert block.global_attention.norm.eps == 1e-6
    assert block.global_attention.embed_dim == 32
    assert block.global_attention.head_dim == 8
    assert block.global_attention.window_size == 8
    assert block.global_attention.query_projection.kernel_size == (1, 1)
    assert block.global_attention.spatial_reduction.kernel_size == (8, 8)
    assert block.global_attention.spatial_reduction.stride == (8, 8)
    assert block.global_attention.spatial_reduction.bias is not None
    assert block.global_attention.key_value_projection.in_features == 32
    assert block.global_attention.key_value_projection.out_features == 64
    assert block.local_attention.qkv.bias is not None


def test_mlp_and_input_validation():
    source = torch.randn(1, 2, 32, 32)
    mlp = MLP()

    assert mlp(source).shape == source.shape

    with pytest.raises(
        ValueError,
        match="B×2×32×32",
    ):
        LocalAttention()(
            torch.randn(1, 32, 16, 16)
        )

    with pytest.raises(
        ValueError,
        match="B×2×32×32",
    ):
        GlobalAttention()(
            torch.randn(1, 2, 16, 32)
        )


def test_asymmetric_dilated_frontend_contract():
    torch.manual_seed(1)

    frontend = AsymmetricDilatedFrontend()
    source = torch.randn(
        3,
        2,
        32,
        32,
        requires_grad=True,
    )

    output = frontend(source)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()

    assert sum(
        parameter.numel()
        for parameter in frontend.parameters()
    ) == 380

    assert len(frontend.main_branch) == 7
    assert frontend.activation.num_parameters == 34
    assert frontend.fusion.in_channels == 34
    assert frontend.fusion.out_channels == 2


def test_frontend_primitive_configuration():
    frontend = AsymmetricDilatedFrontend()

    head = frontend.main_branch[0]
    head_activation = frontend.main_branch[1]
    vertical_block = frontend.main_branch[2]
    vertical = vertical_block[0]
    vertical_activation = frontend.main_branch[3]
    horizontal_block = frontend.main_branch[4]
    horizontal = horizontal_block[0]
    horizontal_activation = frontend.main_branch[5]
    dilated_block = frontend.main_branch[6]
    dilated = dilated_block[0]
    parallel = frontend.parallel_branch
    fusion = frontend.fusion

    assert head.kernel_size == (5, 5)
    assert head.padding == (2, 2)
    assert head.dilation == (1, 1)

    assert vertical.kernel_size == (3, 1)
    assert vertical.padding == (1, 0)
    assert vertical.dilation == (1, 1)

    assert horizontal.kernel_size == (1, 3)
    assert horizontal.padding == (0, 1)
    assert horizontal.dilation == (1, 1)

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

    assert parallel.kernel_size == (1, 1)
    assert parallel.in_channels == 2
    assert parallel.out_channels == 32

    assert fusion.kernel_size == (1, 1)
    assert fusion.in_channels == 34
    assert fusion.out_channels == 2

    assert head.bias is not None
    assert parallel.bias is not None
    assert fusion.bias is not None

    for convolution in (
        vertical,
        horizontal,
        dilated,
    ):
        assert convolution.bias is None

    batch_norms = [
        module
        for module in frontend.modules()
        if isinstance(module, torch.nn.BatchNorm2d)
    ]
    assert batch_norms == [
        vertical_block[1],
        horizontal_block[1],
        dilated_block[1],
    ]
    assert all(
        norm.num_features == 2
        and norm.eps == 1e-5
        and norm.momentum == 0.1
        and norm.affine
        and norm.track_running_stats
        for norm in batch_norms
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
def test_dcanet_encoder_reductions(
    reduction,
    latent_dim,
):
    torch.manual_seed(1)

    encoder = DCANetEncoder(reduction).eval()
    source = torch.randn(2, 2, 32, 32)

    with torch.inference_mode():
        latent = encoder(source)

    assert latent.shape == (2, latent_dim)
    assert torch.isfinite(latent).all()
    assert encoder.reduction == reduction
    assert encoder.latent_dim == latent_dim


def test_dcanet_encoder_intermediate_contract():
    torch.manual_seed(1)

    encoder = DCANetEncoder(16).eval()
    source = torch.randn(2, 2, 32, 32)

    with torch.inference_mode():
        features = encoder.frontend(source)
        attended = encoder.stb(features)
        normalized = encoder.pre_scale_norm(
            attended
        )
        expanded = encoder.upsample(normalized)
        restored = encoder.downsample(expanded)
        residual = encoder.output_norm(
            features + restored
        )
        latent = encoder.compression(
            residual.flatten(1)
        )

    assert features.shape == (2, 2, 32, 32)
    assert attended.shape == (2, 2, 32, 32)
    assert normalized.shape == (2, 2, 32, 32)
    assert expanded.shape == (2, 2, 64, 64)
    assert restored.shape == (2, 2, 32, 32)
    assert residual.shape == (2, 2, 32, 32)
    assert residual.flatten(1).shape == (2, 2048)
    assert latent.shape == (2, 128)

    assert encoder.pre_scale_norm.eps == 1e-6
    assert encoder.output_norm.eps == 1e-6

    assert encoder.upsample.kernel_size == (4, 4)
    assert encoder.upsample.stride == (2, 2)
    assert encoder.upsample.padding == (1, 1)
    assert encoder.upsample.bias is not None

    assert encoder.downsample.kernel_size == (4, 4)
    assert encoder.downsample.stride == (2, 2)
    assert encoder.downsample.padding == (1, 1)
    assert encoder.downsample.bias is not None


def test_dcanet_encoder_backward():
    torch.manual_seed(1)

    encoder = DCANetEncoder(16)
    source = torch.randn(
        2,
        2,
        32,
        32,
        requires_grad=True,
    )

    latent = encoder(source)
    loss = latent.square().mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert source.grad is not None
    assert torch.isfinite(source.grad).all()

    assert encoder.frontend.fusion.weight.grad is not None
    assert encoder.stb.local_attention.qkv.weight.grad is not None
    assert encoder.stb.global_attention.key_value_projection.weight.grad is not None
    assert encoder.upsample.weight.grad is not None
    assert encoder.downsample.weight.grad is not None
    assert encoder.compression.weight.grad is not None

    assert sum(
        parameter.numel()
        for parameter in encoder.parameters()
    ) == 278_082


def test_dcanet_encoder_rejects_invalid_reduction():
    with pytest.raises(
        ValueError,
        match="reduction must be one of",
    ):
        DCANetEncoder(3)


def test_convbn_same_padding_contract():
    cases = [
        (3, (1, 1)),
        ((1, 3), (0, 1)),
        ((3, 1), (1, 0)),
        ((1, 5), (0, 2)),
        ((5, 1), (2, 0)),
        (1, (0, 0)),
    ]

    source = torch.randn(2, 2, 32, 32)

    for kernel_size, expected_padding in cases:
        block = ConvBN(
            2,
            2,
            kernel_size,
        )
        convolution = block[0]

        assert convolution.padding == expected_padding
        assert convolution.bias is None

        with torch.inference_mode():
            output = block.eval()(source)

        assert output.shape == source.shape

    dilated = ConvBN(2, 2, 3, dilation=2)
    convolution = dilated[0]
    assert convolution.padding == (2, 2)
    assert convolution.dilation == (2, 2)
    assert convolution.bias is None

    with torch.inference_mode():
        output = dilated.eval()(source)

    assert output.shape == source.shape


def test_crblock_primitive_contract():
    block = CRBlock()

    path_a_convolutions = [
        block.path_a[0][0],
        block.path_a[2][0],
        block.path_a[4][0],
    ]
    path_b_convolutions = [
        block.path_b[0][0],
        block.path_b[2][0],
    ]
    fusion_convolution = block.fusion[0]

    assert [
        layer.kernel_size
        for layer in path_a_convolutions
    ] == [
        (3, 3),
        (1, 3),
        (3, 1),
    ]

    assert [
        layer.kernel_size
        for layer in path_b_convolutions
    ] == [
        (1, 5),
        (5, 1),
    ]

    assert fusion_convolution.kernel_size == (1, 1)
    assert fusion_convolution.in_channels == 14
    assert fusion_convolution.out_channels == 2

    convolutions = (
        path_a_convolutions
        + path_b_convolutions
        + [fusion_convolution]
    )

    assert all(
        convolution.bias is None
        for convolution in convolutions
    )

    batch_norms = [
        module
        for module in block.modules()
        if isinstance(module, torch.nn.BatchNorm2d)
    ]

    assert len(batch_norms) == 6
    assert all(
        norm.eps == 1e-5
        and norm.momentum == 0.1
        and norm.affine
        and norm.track_running_stats
        for norm in batch_norms
    )

    activations = [
        module
        for module in block.modules()
        if isinstance(module, torch.nn.LeakyReLU)
    ]

    assert len(activations) == 4
    assert all(
        activation.negative_slope == 0.3
        and activation.inplace
        for activation in activations
    )

    assert sum(
        parameter.numel()
        for parameter in block.parameters()
    ) == 837


def test_crblock_forward_and_backward():
    torch.manual_seed(1)

    block = CRBlock()
    source = torch.randn(
        3,
        2,
        32,
        32,
        requires_grad=True,
    )

    output = block(source)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == source.shape
    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)

    assert source.grad is not None
    assert torch.isfinite(source.grad).all()

    assert block.path_a[0][0].weight.grad is not None
    assert block.path_a[2][0].weight.grad is not None
    assert block.path_a[4][0].weight.grad is not None
    assert block.path_b[0][0].weight.grad is not None
    assert block.path_b[2][0].weight.grad is not None
    assert block.fusion[0].weight.grad is not None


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
def test_dcanet_decoder_reductions(
    reduction,
    latent_dim,
):
    torch.manual_seed(1)

    decoder = DCANetDecoder(reduction).eval()
    latent = torch.randn(2, latent_dim)

    with torch.inference_mode():
        output = decoder(latent)

    assert output.shape == (2, 2, 32, 32)
    assert torch.isfinite(output).all()
    assert output.min() >= 0.0
    assert output.max() <= 1.0
    assert decoder.reduction == reduction
    assert decoder.latent_dim == latent_dim


def test_dcanet_decoder_intermediate_contract():
    torch.manual_seed(1)

    decoder = DCANetDecoder(16).eval()
    latent = torch.randn(2, 128)

    with torch.inference_mode():
        expanded = decoder.expansion(latent)
        expanded = expanded.reshape(
            2,
            2,
            32,
            32,
        )

        cnn_features = decoder.cnn_stem(
            expanded
        )
        transformer_features = (
            decoder.transformer_entry(expanded)
        )

        first_fusion = (
            transformer_features + cnn_features
        )
        first_stb = decoder.stb(first_fusion)
        first_normalized = decoder.first_norm(
            first_stb
        )

        upsampled = decoder.upsample(
            first_normalized
        )
        downsampled = decoder.downsample(
            upsampled
        )

        second_fusion = (
            downsampled + cnn_features
        )
        second_stb = decoder.stb(second_fusion)
        second_normalized = decoder.second_norm(
            second_stb
        )
        output = decoder.reconstruction(
            second_normalized
        )

    assert expanded.shape == (2, 2, 32, 32)
    assert cnn_features.shape == (2, 2, 32, 32)
    assert transformer_features.shape == (2, 2, 32, 32)
    assert first_fusion.shape == (2, 2, 32, 32)
    assert first_stb.shape == (2, 2, 32, 32)
    assert first_normalized.shape == (2, 2, 32, 32)
    assert upsampled.shape == (2, 2, 64, 64)
    assert downsampled.shape == (2, 2, 32, 32)
    assert second_fusion.shape == (2, 2, 32, 32)
    assert second_stb.shape == (2, 2, 32, 32)
    assert second_normalized.shape == (2, 2, 32, 32)
    assert output.shape == (2, 2, 32, 32)

    assert decoder.transformer_entry.bias is not None
    assert decoder.first_norm.eps == 1e-6
    assert decoder.second_norm.eps == 1e-6

    assert decoder.upsample.kernel_size == (4, 4)
    assert decoder.upsample.stride == (2, 2)
    assert decoder.upsample.padding == (1, 1)
    assert decoder.upsample.bias is not None

    assert decoder.downsample.kernel_size == (4, 4)
    assert decoder.downsample.stride == (2, 2)
    assert decoder.downsample.padding == (1, 1)
    assert decoder.downsample.bias is not None

    assert sum(
        parameter.numel()
        for parameter in decoder.parameters()
    ) == 280_665


def test_decoder_uses_one_stb_twice():
    torch.manual_seed(1)

    decoder = DCANetDecoder(16).eval()
    latent = torch.randn(1, 128)

    stb_modules = [
        module
        for module in decoder.modules()
        if isinstance(module, STB)
    ]

    assert len(stb_modules) == 1
    assert stb_modules[0] is decoder.stb

    calls = []

    def record_call(module, inputs, output):
        calls.append(output.shape)

    handle = decoder.stb.register_forward_hook(
        record_call
    )

    try:
        with torch.inference_mode():
            decoder(latent)
    finally:
        handle.remove()

    assert calls == [
        torch.Size([1, 2, 32, 32]),
        torch.Size([1, 2, 32, 32]),
    ]


def test_dcanet_decoder_backward():
    torch.manual_seed(1)

    decoder = DCANetDecoder(16)
    latent = torch.randn(
        2,
        128,
        requires_grad=True,
    )

    output = decoder(latent)
    loss = output.square().mean()
    loss.backward()

    assert torch.isfinite(output).all()
    assert torch.isfinite(loss)

    assert latent.grad is not None
    assert torch.isfinite(latent.grad).all()

    assert decoder.expansion.weight.grad is not None
    assert decoder.cnn_stem[0][0].weight.grad is not None
    assert decoder.cnn_stem[2].fusion[0].weight.grad is not None
    assert decoder.transformer_entry.weight.grad is not None
    assert decoder.stb.local_attention.qkv.weight.grad is not None
    assert decoder.stb.global_attention.key_value_projection.weight.grad is not None
    assert decoder.upsample.weight.grad is not None
    assert decoder.downsample.weight.grad is not None


def test_dcanet_decoder_rejects_invalid_latent():
    decoder = DCANetDecoder(16)

    with pytest.raises(
        ValueError,
        match="Expected latent tensor",
    ):
        decoder(
            torch.randn(2, 127)
        )

    with pytest.raises(
        ValueError,
        match="Expected latent tensor",
    ):
        decoder(
            torch.randn(2, 128, 1)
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
def test_dcanet_complete_reductions(
    reduction,
    latent_dim,
):
    torch.manual_seed(1)

    model = DCANet(reduction).eval()
    source = torch.rand(2, 2, 32, 32)

    with torch.inference_mode():
        latent = model.encoder(source)
        output = model.decoder(latent)
        direct_output = model(source)

    assert latent.shape == (2, latent_dim)
    assert output.shape == source.shape
    assert direct_output.shape == source.shape
    assert torch.isfinite(latent).all()
    assert torch.isfinite(output).all()

    assert output.min() >= 0.0
    assert output.max() <= 1.0

    torch.testing.assert_close(
        direct_output,
        output,
        rtol=0,
        atol=0,
    )


def test_dcanet_complete_adam_update():
    torch.manual_seed(1)

    model = DCANet(16)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=2e-3,
    )
    source = torch.rand(2, 2, 32, 32)

    encoder_before = (
        model.encoder.compression.weight
        .detach()
        .clone()
    )
    decoder_before = (
        model.decoder.expansion.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad()
    output = model(source)
    loss = torch.nn.functional.mse_loss(
        output,
        source,
    )
    loss.backward()

    gradient_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradient_parameters
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in gradient_parameters
    )

    optimizer.step()

    assert not torch.equal(
        encoder_before,
        model.encoder.compression.weight,
    )
    assert not torch.equal(
        decoder_before,
        model.decoder.expansion.weight,
    )

    assert torch.isfinite(loss)
    assert output.shape == source.shape
    assert output.min() >= 0.0
    assert output.max() <= 1.0

    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) == 558_747


def test_dcanet_initialization_contract():
    torch.manual_seed(1)

    model = DCANet(16)

    frontend = model.encoder.frontend

    for activation in (
        frontend.main_branch[1],
        frontend.main_branch[3],
        frontend.main_branch[5],
        frontend.activation,
    ):
        torch.testing.assert_close(
            activation.weight,
            torch.full_like(
                activation.weight,
                0.3,
            ),
        )

    batch_norms = [
        module
        for module in model.modules()
        if isinstance(module, torch.nn.BatchNorm2d)
    ]

    assert len(batch_norms) == 10

    for norm in batch_norms:
        torch.testing.assert_close(
            norm.weight,
            torch.ones_like(norm.weight),
        )
        torch.testing.assert_close(
            norm.bias,
            torch.zeros_like(norm.bias),
        )

    layer_norms = [
        module
        for module in model.modules()
        if isinstance(module, torch.nn.LayerNorm)
    ]

    assert len(layer_norms) == 14

    for norm in layer_norms:
        torch.testing.assert_close(
            norm.weight,
            torch.ones_like(norm.weight),
        )
        torch.testing.assert_close(
            norm.bias,
            torch.zeros_like(norm.bias),
        )

    assert (
        model.encoder.frontend.fusion.bias
        is not None
    )
    assert (
        model.decoder.transformer_entry.bias
        is not None
    )
    assert (
        model.decoder.cnn_stem[0][0].bias
        is None
    )


def test_dcanet_eval_preserves_batchnorm_buffers():
    torch.manual_seed(1)

    model = DCANet(16).eval()
    source = torch.rand(4, 2, 32, 32)

    batch_norms = [
        module
        for module in model.modules()
        if isinstance(module, torch.nn.BatchNorm2d)
    ]

    means_before = [
        module.running_mean.detach().clone()
        for module in batch_norms
    ]
    variances_before = [
        module.running_var.detach().clone()
        for module in batch_norms
    ]
    batches_before = [
        module.num_batches_tracked.detach().clone()
        for module in batch_norms
    ]

    with torch.inference_mode():
        output = model(source)

    assert output.shape == source.shape

    for index, module in enumerate(batch_norms):
        torch.testing.assert_close(
            module.running_mean,
            means_before[index],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            module.running_var,
            variances_before[index],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            module.num_batches_tracked,
            batches_before[index],
            rtol=0,
            atol=0,
        )


def test_dcanet_package_and_training_registration():
    from models import DCANet as ExportedDCANet
    from train import MODELS

    assert ExportedDCANet is DCANet
    assert MODELS["dcanet"] == (
        DCANet,
        "dcanet",
    )

def test_dcanet_training_profile():
    from train import learning_rate, training_configuration

    configuration = training_configuration("dcanet")

    assert configuration == {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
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

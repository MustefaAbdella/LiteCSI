import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import Adam

import data
from data import COST2100Dataset
from evaluate import per_sample_nmse
from models import CRNetPublished, LiteCSI
from train import load_checkpoint, save_checkpoint


def test_raw_cost2100_data(monkeypatch, tmp_path):
    root = tmp_path / "cost2100"
    scenario_dir = root / "indoor"
    scenario_dir.mkdir(parents=True)

    mat_path = scenario_dir / "DATA_Htrainin.mat"
    mat_path.touch()

    array = np.random.default_rng(1).random(
        (2, 2048),
        dtype=np.float32,
    )

    monkeypatch.setitem(data.SPLIT_SIZES, "train", 2)
    monkeypatch.setattr(
        data,
        "loadmat",
        lambda *args, **kwargs: {"HT": array},
    )

    dataset = COST2100Dataset(root, "indoor", "train")
    sample = dataset[0]

    assert len(dataset) == 2
    assert sample.shape == (2, 32, 32)
    assert sample.dtype == torch.float32
    assert sample.min() >= 0
    assert sample.max() <= 1
    assert torch.equal(sample.flatten(), torch.from_numpy(array[0]))


def test_crnet_ratios_metric_and_backward():
    expected_latent_dims = {
        4: 512,
        8: 256,
        16: 128,
        32: 64,
        64: 32,
    }
    source = torch.rand(2, 2, 32, 32)

    for reduction, latent_dim in expected_latent_dims.items():
        model = CRNetPublished(reduction).eval()

        with torch.no_grad():
            latent = model.encoder(source)
            reconstruction = model(source)

        assert latent.shape == (2, latent_dim)
        assert reconstruction.shape == source.shape
        assert reconstruction.min() >= 0
        assert reconstruction.max() <= 1

    model = CRNetPublished(16)
    reconstruction = model(source)
    loss = nn.MSELoss()(reconstruction, source)
    loss.backward()

    assert torch.isfinite(loss)
    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    perfect = per_sample_nmse(source, source)

    assert torch.equal(perfect, torch.zeros(2))


def test_checkpoint_round_trip_and_mismatch(tmp_path):
    torch.manual_seed(1)

    model = nn.Linear(4, 2)
    optimizer = Adam(model.parameters(), lr=1e-3)
    settings = {
        "model": "crnet_published",
        "reduction": 16,
    }

    expected_weight = model.weight.detach().clone()
    path = tmp_path / "last.pth"

    state = {
        "settings": settings,
        "epoch": 3,
        "best_validation_nmse": 0.2,
        "history": [],
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }

    save_checkpoint(path, state)

    with torch.no_grad():
        model.weight.add_(10)

    checkpoint = load_checkpoint(
        path,
        model,
        optimizer,
        settings,
        torch.device("cpu"),
    )

    assert checkpoint["epoch"] == 3
    assert torch.equal(model.weight, expected_weight)
    assert path.is_file()
    assert not path.with_suffix(".tmp").exists()

    with pytest.raises(ValueError, match="do not match"):
        load_checkpoint(
            path,
            model,
            optimizer,
            {"model": "crnet_published", "reduction": 32},
            torch.device("cpu"),
        )

def test_litecsi_ratios_and_backward():
    source = torch.rand(1, 2, 32, 32)

    expected_latent_dimensions = {
        4: 512,
        8: 256,
        16: 128,
        32: 64,
        64: 32,
    }

    for reduction, latent_dimension in expected_latent_dimensions.items():
        model = LiteCSI(reduction=reduction)
        model.eval()

        with torch.inference_mode():
            latent = model.encoder(source)
            reconstruction = model.decoder(latent)

        assert latent.shape == (1, latent_dimension)
        assert reconstruction.shape == source.shape
        assert reconstruction.min() >= 0
        assert reconstruction.max() <= 1

    model = LiteCSI(reduction=16)
    reconstruction = model(source)
    loss = torch.nn.functional.mse_loss(
        reconstruction,
        source,
    )
    loss.backward()

    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) == 576_738
    assert model.encoder.compression.weight.grad is not None
    assert model.decoder.expansion.weight.grad is not None
    assert model.decoder.reconstruction[0].weight.grad is not None

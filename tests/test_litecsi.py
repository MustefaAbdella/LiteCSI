"""Minimal critical checks for LiteCSI."""

import numpy as np
import torch
from torch import nn

import data
from data import ChannelStandardizer, COST2100Dataset
from evaluate import per_sample_nmse
from models import CRNetControl
from train import load_checkpoint, make_scheduler, save_checkpoint


def standardizer():
    return ChannelStandardizer([0.5, 0.5], [0.2, 0.3])


def test_data_and_normalization(tmp_path, monkeypatch):
    path = tmp_path / "indoor" / "DATA_Htrainin.mat"
    path.parent.mkdir()
    path.touch()

    monkeypatch.setitem(data.SAMPLES, "train", 2)
    monkeypatch.setattr(
        data,
        "loadmat",
        lambda *args, **kwargs: {
            "HT": np.zeros((2, 2048))
        },
    )

    dataset = COST2100Dataset(
        tmp_path,
        "indoor",
        "train",
        standardizer(),
    )
    sample = dataset[0]

    assert sample.shape == (2, 32, 32)
    assert sample.dtype == torch.float32
    assert torch.allclose(
        standardizer().inverse(sample),
        torch.zeros_like(sample),
    )


def test_model_metric_and_backward():
    torch.manual_seed(1)

    model = CRNetControl(reduction=16)
    target = torch.randn(2, 2, 32, 32)
    latent = model.encoder(target)
    prediction = model.decoder(latent)

    assert latent.shape == (2, 128)
    assert prediction.shape == target.shape
    assert torch.equal(
        per_sample_nmse(
            target,
            target,
            standardizer(),
        ),
        torch.zeros(2),
    )

    loss = per_sample_nmse(
        prediction,
        target,
        standardizer(),
    ).mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert any(
        parameter.grad is not None
        for parameter in model.parameters()
    )


def test_checkpoint_round_trip(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = make_scheduler(optimizer, steps_per_epoch=2)

    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()
    scheduler.step()

    expected = model.weight.detach().clone()
    path = tmp_path / "checkpoint.pth"

    save_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        epoch=3,
        best_nmse=0.25,
        history=[],
    )

    with torch.no_grad():
        model.weight.add_(10)

    checkpoint = load_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        torch.device("cpu"),
    )

    assert torch.equal(model.weight, expected)
    assert checkpoint["epoch"] == 3
    assert checkpoint["best_nmse"] == 0.25

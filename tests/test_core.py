import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import Adam

import data
from data import COST2100Dataset
from evaluate import per_sample_nmse
from train import load_checkpoint, save_checkpoint


def test_raw_cost2100_data(monkeypatch, tmp_path):
    root = tmp_path / "cost2100"
    scenario_dir = root / "indoor"
    scenario_dir.mkdir(parents=True)
    (scenario_dir / "DATA_Htrainin.mat").touch()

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
    assert torch.equal(
        sample.flatten(),
        torch.from_numpy(array[0]),
    )


def test_metric_and_checkpoint_round_trip(tmp_path):
    source = torch.rand(2, 2, 32, 32)
    assert torch.equal(
        per_sample_nmse(source, source),
        torch.zeros(2),
    )

    model = nn.Linear(4, 2)
    optimizer = Adam(model.parameters(), lr=1e-3)
    settings = {
        "model": "test_model",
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
            {"model": "test_model", "reduction": 32},
            torch.device("cpu"),
        )

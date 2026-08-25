"""Essential tests for the LiteCSI data pipeline."""

import numpy as np
import torch
from scipy.io import savemat

import datasets.cost2100 as cost2100_module
from datasets import COST2100Dataset, ChannelStandardizer


def test_cost2100_shape_and_dtype(tmp_path, monkeypatch):
    scenario_dir = tmp_path / "indoor"
    scenario_dir.mkdir()

    source = np.linspace(
        0.0,
        1.0,
        num=2 * 2048,
        dtype=np.float64,
    ).reshape(2, 2048)

    savemat(
        scenario_dir / "DATA_Htestin.mat",
        {"HT": source},
    )

    monkeypatch.setitem(
        cost2100_module._EXPECTED_SAMPLES,
        "test",
        2,
    )

    dataset = COST2100Dataset(
        root=tmp_path,
        scenario="indoor",
        split="test",
    )

    assert len(dataset) == 2
    assert dataset.data.shape == (2, 2, 32, 32)
    assert dataset.data.dtype == torch.float32
    assert dataset[0].shape == (2, 32, 32)


def test_standardization_round_trip():
    standardizer = ChannelStandardizer(
        mean=[0.5, 0.5],
        std=[0.02, 0.03],
    )

    source = torch.rand(
        4,
        2,
        32,
        32,
        dtype=torch.float32,
    )

    standardized = standardizer.normalize(source)
    reconstructed = standardizer.inverse(standardized)

    assert standardized.shape == source.shape
    assert standardized.dtype == torch.float32
    assert torch.allclose(
        reconstructed,
        source,
        atol=1e-6,
        rtol=0.0,
    )

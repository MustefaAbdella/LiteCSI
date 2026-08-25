"""PyTorch dataset for preprocessed COST2100 CSI tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.io import loadmat
from torch import Tensor
from torch.utils.data import Dataset

from .normalization import ChannelStandardizer


_FILE_NAMES = {
    ("indoor", "train"): "DATA_Htrainin.mat",
    ("indoor", "val"): "DATA_Hvalin.mat",
    ("indoor", "test"): "DATA_Htestin.mat",
    ("outdoor", "train"): "DATA_Htrainout.mat",
    ("outdoor", "val"): "DATA_Hvalout.mat",
    ("outdoor", "test"): "DATA_Htestout.mat",
}

_EXPECTED_SAMPLES = {
    "train": 100_000,
    "val": 30_000,
    "test": 20_000,
}


class COST2100Dataset(Dataset[Tensor]):
    """Load one preprocessed COST2100 scenario and split."""

    def __init__(
        self,
        root: str | Path,
        scenario: str,
        split: str,
        standardizer: Optional[ChannelStandardizer] = None,
    ) -> None:
        scenario = scenario.lower()
        split = split.lower()

        if scenario not in {"indoor", "outdoor"}:
            raise ValueError(
                "scenario must be 'indoor' or 'outdoor'."
            )

        if split not in {"train", "val", "test"}:
            raise ValueError(
                "split must be 'train', 'val', or 'test'."
            )

        self.root = Path(root)
        self.scenario = scenario
        self.split = split
        self.standardizer = standardizer

        filename = _FILE_NAMES[(scenario, split)]
        self.path = self.root / scenario / filename

        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        mat_data = loadmat(
            self.path,
            variable_names=["HT"],
        )

        if "HT" not in mat_data:
            raise KeyError(
                f"HT variable is missing from {self.path.name}."
            )

        ht = mat_data["HT"]
        expected_shape = (
            _EXPECTED_SAMPLES[split],
            2048,
        )

        if ht.shape != expected_shape:
            raise ValueError(
                f"Expected HT shape {expected_shape}, "
                f"but found {ht.shape}."
            )

        # Convert once from MATLAB float64 to network-ready float32.
        array = np.asarray(
            ht,
            dtype=np.float32,
            order="C",
        ).reshape(-1, 2, 32, 32)

        self.data = torch.from_numpy(array)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index: int) -> Tensor:
        sample = self.data[index]

        if self.standardizer is not None:
            sample = self.standardizer.normalize(sample)

        return sample

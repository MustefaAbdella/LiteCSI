"""COST2100 dataset loader for DCANet Baseline1."""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset


class COST2100Dataset(Dataset):
    def __init__(self, root, scenario, split):
        if scenario not in ("indoor", "outdoor"):
            raise ValueError("Scenario must be indoor or outdoor.")

        split_sizes = {
            "train": 100_000,
            "val": 30_000,
            "test": 20_000,
        }

        if split not in split_sizes:
            raise ValueError("Split must be train, val, or test.")

        suffix = "in" if scenario == "indoor" else "out"
        filename = f"DATA_H{split}{suffix}.mat"
        path = Path(root) / scenario / filename

        array = loadmat(path, variable_names=["HT"])["HT"]

        expected_shape = (split_sizes[split], 2048)
        if array.shape != expected_shape:
            raise ValueError(
                f"Expected {expected_shape}, found {array.shape}."
            )

        array = np.asarray(
            array, dtype=np.float32, order="C"
        ).reshape(-1, 2, 32, 32)

        self.data = torch.from_numpy(array)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

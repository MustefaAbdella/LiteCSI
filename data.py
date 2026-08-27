"""COST2100 dataset loading."""

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset


FILES = {
    ("indoor", "train"): "DATA_Htrainin.mat",
    ("indoor", "val"): "DATA_Hvalin.mat",
    ("indoor", "test"): "DATA_Htestin.mat",
    ("outdoor", "train"): "DATA_Htrainout.mat",
    ("outdoor", "val"): "DATA_Hvalout.mat",
    ("outdoor", "test"): "DATA_Htestout.mat",
}

SPLIT_SIZES = {
    "train": 100_000,
    "val": 30_000,
    "test": 20_000,
}


class COST2100Dataset(Dataset):
    """Load a preprocessed COST2100 split as raw [0,1] tensors."""

    def __init__(self, root, scenario, split):
        scenario = scenario.lower()
        split = split.lower()

        if scenario not in {"indoor", "outdoor"}:
            raise ValueError("scenario must be 'indoor' or 'outdoor'.")

        if split not in SPLIT_SIZES:
            raise ValueError("split must be 'train', 'val', or 'test'.")

        self.scenario = scenario
        self.split = split
        self.path = Path(root) / scenario / FILES[(scenario, split)]

        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        mat = loadmat(self.path, variable_names=["HT"])

        if "HT" not in mat:
            raise KeyError(f"HT is missing from {self.path.name}.")

        array = mat["HT"]
        expected_shape = (SPLIT_SIZES[split], 2048)

        if array.shape != expected_shape:
            raise ValueError(
                f"Expected {expected_shape}, found {array.shape}."
            )

        array = np.asarray(
            array,
            dtype=np.float32,
            order="C",
        ).reshape(-1, 2, 32, 32)

        self.data = torch.from_numpy(array)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

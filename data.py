"""COST2100 loading and channel-wise normalization."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.utils.data import Dataset


FILES = {
    ("indoor", "train"): "DATA_Htrainin.mat",
    ("indoor", "val"): "DATA_Hvalin.mat",
    ("indoor", "test"): "DATA_Htestin.mat",
    ("outdoor", "train"): "DATA_Htrainout.mat",
    ("outdoor", "val"): "DATA_Hvalout.mat",
    ("outdoor", "test"): "DATA_Htestout.mat",
}

SAMPLES = {
    "train": 100_000,
    "val": 30_000,
    "test": 20_000,
}


class ChannelStandardizer(nn.Module):
    """Normalize the real and imaginary CSI channels."""

    def __init__(self, mean, std):
        super().__init__()

        mean = torch.as_tensor(mean, dtype=torch.float32)
        std = torch.as_tensor(std, dtype=torch.float32)

        if mean.shape != (2,) or std.shape != (2,):
            raise ValueError("mean and std must each contain two values.")

        if torch.any(std <= 0):
            raise ValueError("Standard deviations must be positive.")

        self.register_buffer("mean", mean.view(1, 2, 1, 1))
        self.register_buffer("std", std.view(1, 2, 1, 1))

    def _stats(self, x):
        if x.ndim == 3:
            return self.mean[0], self.std[0]

        if x.ndim == 4:
            return self.mean, self.std

        raise ValueError("Expected shape (2,H,W) or (B,2,H,W).")

    def normalize(self, x):
        mean, std = self._stats(x)
        return (x - mean) / std

    def inverse(self, x):
        mean, std = self._stats(x)
        return x * std + mean

    def forward(self, x):
        return self.normalize(x)


def load_standardizer(metadata_path, scenario):
    """Load training-set statistics for one scenario."""

    with Path(metadata_path).open(encoding="utf-8") as file:
        metadata = json.load(file)

    statistics = metadata["scenarios"][scenario]

    return ChannelStandardizer(
        statistics["mean"],
        statistics["std_population"],
    )


class COST2100Dataset(Dataset):
    """Load one preprocessed COST2100 split."""

    def __init__(
        self,
        root,
        scenario,
        split,
        standardizer=None,
    ):
        scenario = scenario.lower()
        split = split.lower()

        try:
            filename = FILES[(scenario, split)]
        except KeyError as error:
            raise ValueError(
                "Use indoor/outdoor and train/val/test."
            ) from error

        path = Path(root) / scenario / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        array = loadmat(
            path,
            variable_names=["HT"],
        )["HT"]

        expected_shape = (SAMPLES[split], 2048)

        if array.shape != expected_shape:
            raise ValueError(
                f"Expected {expected_shape}, found {array.shape}."
            )

        array = np.asarray(
            array,
            dtype=np.float32,
        ).reshape(-1, 2, 32, 32)

        self.data = torch.from_numpy(array)
        self.standardizer = standardizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = self.data[index]

        if self.standardizer is not None:
            sample = self.standardizer.normalize(sample)

        return sample

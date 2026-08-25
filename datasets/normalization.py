"""Scenario-specific CSI standardization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn


class ChannelStandardizer(nn.Module):
    """Standardize real/imaginary CSI channels using training statistics."""

    def __init__(
        self,
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        super().__init__()

        mean_tensor = torch.as_tensor(
            mean,
            dtype=torch.float32,
        )

        std_tensor = torch.as_tensor(
            std,
            dtype=torch.float32,
        )

        if mean_tensor.shape != (2,):
            raise ValueError("mean must contain two channel values.")

        if std_tensor.shape != (2,):
            raise ValueError("std must contain two channel values.")

        if torch.any(std_tensor <= 0):
            raise ValueError("All standard deviations must be positive.")

        self.register_buffer(
            "mean",
            mean_tensor.view(1, 2, 1, 1),
        )

        self.register_buffer(
            "std",
            std_tensor.view(1, 2, 1, 1),
        )

    def _statistics(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if not torch.is_floating_point(x):
            raise TypeError("CSI input must be floating point.")

        if x.ndim == 3:
            if x.shape[0] != 2:
                raise ValueError(
                    "A single CSI sample must have shape (2,H,W)."
                )
            return self.mean[0], self.std[0]

        if x.ndim == 4:
            if x.shape[1] != 2:
                raise ValueError(
                    "A CSI batch must have shape (B,2,H,W)."
                )
            return self.mean, self.std

        raise ValueError(
            "CSI input must have shape (2,H,W) or (B,2,H,W)."
        )

    def normalize(self, x: Tensor) -> Tensor:
        """Map source CSI to the standardized domain."""
        mean, std = self._statistics(x)
        return (x - mean) / std

    def inverse(self, x: Tensor) -> Tensor:
        """Map standardized CSI back to the source domain."""
        mean, std = self._statistics(x)
        return x * std + mean

    def forward(self, x: Tensor) -> Tensor:
        return self.normalize(x)


def load_standardizer(
    metadata_path: str | Path,
    scenario: str,
) -> ChannelStandardizer:
    """Load indoor or outdoor training statistics from JSON."""

    scenario = scenario.lower()

    if scenario not in {"indoor", "outdoor"}:
        raise ValueError(
            "scenario must be 'indoor' or 'outdoor'."
        )

    path = Path(metadata_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    try:
        statistics = metadata["scenarios"][scenario]
        mean = statistics["mean"]
        std = statistics["std_population"]
    except KeyError as error:
        raise ValueError(
            f"Invalid normalization metadata: missing {error}."
        ) from error

    return ChannelStandardizer(mean=mean, std=std)

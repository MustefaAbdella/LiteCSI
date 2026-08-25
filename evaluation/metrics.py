"""Primary reconstruction metrics for LiteCSI."""

from __future__ import annotations

import torch
from torch import Tensor

from datasets.normalization import ChannelStandardizer


def _inverse_standardize(
    x: Tensor,
    standardizer: ChannelStandardizer,
) -> Tensor:
    """Return a standardized tensor to the source CSI domain."""

    mean = standardizer.mean.to(
        device=x.device,
        dtype=x.dtype,
    )

    std = standardizer.std.to(
        device=x.device,
        dtype=x.dtype,
    )

    return x * std + mean


def per_sample_nmse(
    prediction: Tensor,
    target: Tensor,
    standardizer: ChannelStandardizer,
    source_offset: float = 0.5,
) -> Tensor:
    """Calculate source-domain linear NMSE for every sample."""

    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must have identical shapes."
        )

    if prediction.ndim != 4 or prediction.shape[1] != 2:
        raise ValueError(
            "Expected prediction and target shape (B,2,H,W)."
        )

    if not torch.is_floating_point(prediction):
        raise TypeError("prediction must be floating point.")

    if not torch.is_floating_point(target):
        raise TypeError("target must be floating point.")

    if prediction.device != target.device:
        raise ValueError(
            "prediction and target must use the same device."
        )

    if prediction.dtype != target.dtype:
        raise ValueError(
            "prediction and target must use the same dtype."
        )

    prediction_source = _inverse_standardize(
        prediction,
        standardizer,
    )

    target_source = _inverse_standardize(
        target,
        standardizer,
    )

    prediction_centered = prediction_source - source_offset
    target_centered = target_source - source_offset

    error = prediction_centered - target_centered

    error_energy = error.square().flatten(1).sum(dim=1)
    target_energy = (
        target_centered.square().flatten(1).sum(dim=1)
    )

    if torch.any(target_energy <= 0):
        raise ValueError(
            "NMSE is undefined for a zero-energy target."
        )

    return error_energy / target_energy


def mean_nmse(per_sample_values: Tensor) -> Tensor:
    """Average per-sample NMSE values in the linear domain."""

    if per_sample_values.ndim != 1:
        raise ValueError(
            "per_sample_values must be a one-dimensional tensor."
        )

    if per_sample_values.numel() == 0:
        raise ValueError(
            "per_sample_values must not be empty."
        )

    if torch.any(per_sample_values < 0):
        raise ValueError("NMSE values must be non-negative.")

    return per_sample_values.mean()


def linear_to_db(linear_value: Tensor) -> Tensor:
    """Convert one non-negative linear metric value to decibels."""

    if linear_value.ndim != 0:
        raise ValueError(
            "linear_value must be a scalar tensor."
        )

    if linear_value < 0:
        raise ValueError(
            "linear_value must be non-negative."
        )

    return 10.0 * torch.log10(linear_value)

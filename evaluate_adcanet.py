"""Evaluation utilities for ADCANet."""

from __future__ import annotations

import math

import torch


def per_sample_nmse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    source_offset: float = 0.5,
) -> torch.Tensor:
    """Return one centered-domain NMSE value per sample."""

    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target shapes must match."
        )

    centered_prediction = (
        prediction - source_offset
    )
    centered_target = (
        target - source_offset
    )

    error_power = (
        centered_prediction
        .sub(centered_target)
        .square()
        .flatten(start_dim=1)
        .sum(dim=1)
    )

    target_power = (
        centered_target
        .square()
        .flatten(start_dim=1)
        .sum(dim=1)
    )

    if torch.any(target_power <= 0):
        raise ValueError(
            "NMSE is undefined for a zero-power target."
        )

    return error_power / target_power


def nmse_db(
    nmse: float,
) -> float:
    """Convert linear NMSE into decibels."""

    value = float(nmse)

    if value <= 0:
        raise ValueError(
            "Linear NMSE must be positive."
        )

    return 10.0 * math.log10(value)


def count_parameters(
    model: torch.nn.Module,
) -> int:
    """Return the number of trainable model parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    source_offset: float = 0.5,
) -> float:
    """Return sample-averaged linear NMSE."""

    model.eval()

    total_nmse = 0.0
    total_samples = 0

    for target in data_loader:
        target = target.to(
            device,
            non_blocking=True,
        )

        prediction = model(target)

        values = per_sample_nmse(
            prediction,
            target,
            source_offset=source_offset,
        )

        total_nmse += values.sum().item()
        total_samples += target.shape[0]

    if total_samples == 0:
        raise ValueError(
            "Evaluation data loader is empty."
        )

    return total_nmse / total_samples

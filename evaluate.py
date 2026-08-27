"""NMSE and model evaluation utilities."""

import math

import torch


def per_sample_nmse(prediction, target, source_offset=0.5):
    """Return one centered-domain NMSE value per sample."""

    prediction = prediction - source_offset
    target = target - source_offset

    error_power = (
        (prediction - target)
        .square()
        .flatten(start_dim=1)
        .sum(dim=1)
    )

    target_power = (
        target
        .square()
        .flatten(start_dim=1)
        .sum(dim=1)
    )

    return error_power / target_power


def nmse_db(nmse):
    """Convert a mean linear NMSE value to decibels."""

    return 10.0 * math.log10(float(nmse))


@torch.no_grad()
def evaluate(model, data_loader, device, source_offset=0.5):
    """Return sample-averaged linear NMSE."""

    model.eval()
    total_nmse = 0.0
    total_samples = 0

    for target in data_loader:
        target = target.to(device, non_blocking=True)
        prediction = model(target)

        values = per_sample_nmse(
            prediction,
            target,
            source_offset,
        )

        total_nmse += values.sum().item()
        total_samples += target.shape[0]

    if total_samples == 0:
        raise ValueError("Evaluation data loader is empty.")

    return total_nmse / total_samples


def count_parameters(model):
    """Return the number of trainable parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

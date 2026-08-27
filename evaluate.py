"""Physical-domain NMSE and model evaluation."""

import math

import torch


def inverse_standardize(x, standardizer):
    """Return standardized CSI to the source domain."""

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
    prediction,
    target,
    standardizer,
    source_offset=0.5,
):
    """Calculate linear NMSE independently for each sample."""

    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target shapes must match."
        )

    prediction = (
        inverse_standardize(prediction, standardizer)
        - source_offset
    )
    target = (
        inverse_standardize(target, standardizer)
        - source_offset
    )

    error_energy = (
        (prediction - target)
        .square()
        .flatten(1)
        .sum(1)
    )
    target_energy = (
        target
        .square()
        .flatten(1)
        .sum(1)
    )

    if torch.any(target_energy <= 0):
        raise ValueError(
            "NMSE is undefined for zero-energy targets."
        )

    return error_energy / target_energy


def nmse_db(linear_nmse):
    """Convert a mean linear NMSE value to decibels."""

    return 10.0 * math.log10(float(linear_nmse))


def evaluate(
    model,
    loader,
    standardizer,
    device,
    source_offset=0.5,
):
    """Evaluate a model using sample-wise physical-domain NMSE."""

    model.eval()
    nmse_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for target in loader:
            if isinstance(target, (tuple, list)):
                target = target[0]

            target = target.to(device)
            prediction = model(target)

            values = per_sample_nmse(
                prediction,
                target,
                standardizer,
                source_offset,
            )

            nmse_sum += values.sum().item()
            sample_count += target.size(0)

    if sample_count == 0:
        raise ValueError("The data loader is empty.")

    linear_nmse = nmse_sum / sample_count

    return {
        "nmse": linear_nmse,
        "nmse_db": nmse_db(linear_nmse),
        "samples": sample_count,
    }


def count_parameters(model):
    """Return the number of trainable parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

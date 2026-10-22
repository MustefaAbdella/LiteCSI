"""Evaluation metrics for DCANet Baseline1."""

import math

import torch


def per_sample_nmse(reconstructions, targets):
    error_power = (
        (reconstructions - targets)
        .square()
        .flatten(1)
        .sum(dim=1)
    )

    signal_power = (
        (targets - 0.5)
        .square()
        .flatten(1)
        .sum(dim=1)
    )

    return error_power / signal_power.clamp_min(1e-12)


def nmse_db(nmse_linear):
    return 10.0 * math.log10(max(nmse_linear, 1e-12))


@torch.inference_mode()
def evaluate(model, loader, device="cuda"):
    model.eval()

    squared_error_sum = 0.0
    nmse_sum = 0.0
    sample_count = 0
    element_count = 0

    for batch in loader:
        inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
        inputs = inputs.to(device, non_blocking=True)

        reconstructions = model(inputs)

        squared_error_sum += (
            (reconstructions - inputs).square().double().sum().item()
        )
        nmse_sum += (
            per_sample_nmse(reconstructions, inputs).double().sum().item()
        )

        sample_count += inputs.shape[0]
        element_count += inputs.numel()

    if sample_count == 0:
        raise ValueError("The evaluation loader is empty.")

    mean_nmse = nmse_sum / sample_count

    return {
        "samples": sample_count,
        "mse": squared_error_sum / element_count,
        "nmse_linear": mean_nmse,
        "nmse_db": nmse_db(mean_nmse),
    }

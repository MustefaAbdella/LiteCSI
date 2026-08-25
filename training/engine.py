"""Reusable training and validation epoch engine."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


def _extract_tensor(batch: Any) -> Tensor:
    """Extract the CSI tensor from a DataLoader batch."""

    if isinstance(batch, Tensor):
        return batch

    if (
        isinstance(batch, (tuple, list))
        and len(batch) == 1
        and isinstance(batch[0], Tensor)
    ):
        return batch[0]

    raise TypeError(
        "Expected a Tensor batch or a one-element tensor sequence."
    )


def _empty_statistics() -> dict[str, float | int]:
    return {
        "nmse_sum": 0.0,
        "samples": 0,
        "batches": 0,
    }


def _finalize_statistics(
    statistics: dict[str, float | int],
) -> dict[str, float | int]:
    samples = int(statistics["samples"])

    if samples == 0:
        raise ValueError("The DataLoader produced no samples.")

    return {
        "nmse_linear": (
            float(statistics["nmse_sum"]) / samples
        ),
        "samples": samples,
        "batches": int(statistics["batches"]),
    }


def train_one_epoch(
    model: nn.Module,
    data_loader: Iterable,
    loss_function: nn.Module,
    optimizer: Optimizer,
    scheduler: Any,
    device: torch.device,
    gradient_clip_norm: float | None = None,
) -> dict[str, float | int]:
    """Train for one epoch and return sample-weighted statistics."""

    model.train()
    statistics = _empty_statistics()

    for batch in data_loader:
        target = _extract_tensor(batch).to(device)
        batch_size = target.shape[0]

        optimizer.zero_grad(set_to_none=True)

        prediction = model(target)
        loss = loss_function(prediction, target)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "A non-finite training loss was detected."
            )

        loss.backward()

        if gradient_clip_norm is not None:
            if gradient_clip_norm <= 0:
                raise ValueError(
                    "gradient_clip_norm must be positive."
                )

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip_norm,
            )

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        statistics["nmse_sum"] += (
            float(loss.detach().item()) * batch_size
        )
        statistics["samples"] += batch_size
        statistics["batches"] += 1

    result = _finalize_statistics(statistics)
    result["learning_rate"] = float(
        optimizer.param_groups[0]["lr"]
    )

    return result


def validate_one_epoch(
    model: nn.Module,
    data_loader: Iterable,
    loss_function: nn.Module,
    device: torch.device,
) -> dict[str, float | int]:
    """Validate without gradients using sample-weighted aggregation."""

    model.eval()
    statistics = _empty_statistics()

    with torch.no_grad():
        for batch in data_loader:
            target = _extract_tensor(batch).to(device)
            batch_size = target.shape[0]

            prediction = model(target)
            loss = loss_function(prediction, target)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "A non-finite validation loss was detected."
                )

            statistics["nmse_sum"] += (
                float(loss.item()) * batch_size
            )
            statistics["samples"] += batch_size
            statistics["batches"] += 1

    return _finalize_statistics(statistics)

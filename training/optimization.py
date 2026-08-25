"""Optimizer and learning-rate schedule construction."""

from __future__ import annotations

import math
from collections.abc import Mapping

from torch import nn
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_optimizer(
    model: nn.Module,
    config: Mapping,
) -> Optimizer:
    """Build the approved Adam optimizer."""

    if config["name"].lower() != "adam":
        raise ValueError("Only the Adam optimizer is supported.")

    betas = tuple(float(value) for value in config["betas"])

    if len(betas) != 2:
        raise ValueError("Adam betas must contain two values.")

    return Adam(
        model.parameters(),
        lr=float(config["learning_rate_peak"]),
        betas=betas,
        eps=float(config["epsilon"]),
        weight_decay=float(config["weight_decay"]),
    )


def build_lr_scheduler(
    optimizer: Optimizer,
    config: Mapping,
    total_epochs: int,
    steps_per_epoch: int,
) -> LambdaLR:
    """Build per-step linear warm-up followed by cosine decay."""

    if config["name"].lower() != "warmup_cosine":
        raise ValueError(
            "Only the warmup_cosine scheduler is supported."
        )

    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive.")

    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive.")

    warmup_epochs = int(config["warmup_epochs"])

    if not 0 < warmup_epochs < total_epochs:
        raise ValueError(
            "warmup_epochs must be between zero and total_epochs."
        )

    peak_lr = float(
        optimizer.param_groups[0]["lr"]
    )

    start_lr = float(config["learning_rate_start"])
    minimum_lr = float(
        config["learning_rate_minimum"]
    )

    if not 0 < minimum_lr <= start_lr < peak_lr:
        raise ValueError(
            "Expected 0 < minimum_lr <= start_lr < peak_lr."
        )

    total_steps = total_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    start_factor = start_lr / peak_lr
    minimum_factor = minimum_lr / peak_lr

    def learning_rate_factor(step: int) -> float:
        if step <= warmup_steps:
            progress = step / warmup_steps

            return (
                start_factor
                + (1.0 - start_factor) * progress
            )

        cosine_progress = (
            (step - warmup_steps)
            / (total_steps - warmup_steps)
        )

        cosine_progress = min(
            max(cosine_progress, 0.0),
            1.0,
        )

        cosine_value = 0.5 * (
            1.0 + math.cos(math.pi * cosine_progress)
        )

        return (
            minimum_factor
            + (1.0 - minimum_factor) * cosine_value
        )

    return LambdaLR(
        optimizer,
        lr_lambda=learning_rate_factor,
    )

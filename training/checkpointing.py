"""Training checkpoint persistence and restoration."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


def configuration_hash(config: Mapping) -> str:
    """Return a deterministic SHA-256 hash of a configuration."""

    serialized = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Any,
    epoch: int,
    global_step: int,
    best_validation_nmse: float,
    config: Mapping,
    metadata: Mapping,
) -> None:
    """Atomically save a resumable training checkpoint."""

    if epoch < 0:
        raise ValueError("epoch must be non-negative.")

    if global_step < 0:
        raise ValueError("global_step must be non-negative.")

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_validation_nmse": float(
            best_validation_nmse
        ),
        "config": dict(config),
        "config_hash": configuration_hash(config),
        "metadata": dict(metadata),
    }

    torch.save(state, temporary_path)
    os.replace(temporary_path, checkpoint_path)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: Any = None,
    expected_config: Mapping | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load and restore a checkpoint."""

    checkpoint_path = Path(path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )

    required_keys = {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "epoch",
        "global_step",
        "best_validation_nmse",
        "config",
        "config_hash",
        "metadata",
    }

    missing_keys = required_keys - set(checkpoint)

    if missing_keys:
        raise ValueError(
            f"Checkpoint is missing keys: {sorted(missing_keys)}"
        )

    stored_hash = configuration_hash(
        checkpoint["config"]
    )

    if stored_hash != checkpoint["config_hash"]:
        raise ValueError(
            "Stored checkpoint configuration hash is invalid."
        )

    if expected_config is not None:
        expected_hash = configuration_hash(
            expected_config
        )

        if expected_hash != checkpoint["config_hash"]:
            raise ValueError(
                "Checkpoint configuration does not match "
                "the expected configuration."
            )

    model.load_state_dict(checkpoint["model_state"])

    if optimizer is not None:
        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

    if scheduler is not None:
        scheduler_state = checkpoint["scheduler_state"]

        if scheduler_state is None:
            raise ValueError(
                "Checkpoint contains no scheduler state."
            )

        scheduler.load_state_dict(scheduler_state)

    return checkpoint

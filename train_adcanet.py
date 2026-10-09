"""Train ADCANet on the COST2100 dataset."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

from data import COST2100Dataset
from evaluate_adcanet import (
    count_parameters,
    evaluate,
    nmse_db,
    per_sample_nmse,
)
from models.adcanet import ADCANet


SUPPORTED_REDUCTIONS = {
    4,
    8,
    16,
    32,
    64,
}

DEFAULT_CONFIGURATION = {
    "epochs": 2500,
    "batch_size": 200,
    "peak_lr": 2e-3,
    "minimum_lr": 5e-5,
    "warmup_epochs": 30,
    "schedule": "warmup_cosine",
    "adam_betas": (0.9, 0.999),
    "adam_eps": 1e-8,
    "initialization": "xavier_uniform",
}


def set_seed(
    seed: int,
) -> None:
    """Seed software RNGs without deterministic CUDA mode."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Normal performance-oriented CUDA execution.
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def capture_random_states(
    train_generator: torch.Generator,
) -> dict:
    """Capture random states required for resumption."""

    states = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "train_generator_state": (
            train_generator.get_state()
        ),
    }

    if torch.cuda.is_available():
        states["cuda_rng_state_all"] = (
            torch.cuda.get_rng_state_all()
        )
    else:
        states["cuda_rng_state_all"] = None

    return states


def restore_random_states(
    checkpoint: dict,
    train_generator: torch.Generator,
) -> None:
    """Restore random states from a checkpoint."""

    required_keys = {
        "python_rng_state",
        "numpy_rng_state",
        "torch_rng_state",
        "train_generator_state",
        "cuda_rng_state_all",
    }

    missing = required_keys.difference(
        checkpoint
    )

    if missing:
        raise ValueError(
            "Checkpoint is missing random states: "
            f"{sorted(missing)}"
        )

    random.setstate(
        checkpoint["python_rng_state"]
    )

    np.random.set_state(
        checkpoint["numpy_rng_state"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"].cpu()
    )

    train_generator.set_state(
        checkpoint[
            "train_generator_state"
        ].cpu()
    )

    cuda_states = checkpoint[
        "cuda_rng_state_all"
    ]

    if (
        cuda_states is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.set_rng_state_all(
            [
                state.cpu()
                for state in cuda_states
            ]
        )


def initialize_weights(
    model: torch.nn.Module,
    method: str | None,
) -> None:
    """Initialize convolutional and linear weights."""

    if method is None:
        return

    if method != "xavier_uniform":
        raise ValueError(
            "initialization must be None "
            "or 'xavier_uniform'."
        )

    for module in model.modules():
        if isinstance(
            module,
            (
                torch.nn.Conv2d,
                torch.nn.Linear,
            ),
        ):
            torch.nn.init.xavier_uniform_(
                module.weight
            )

            if module.bias is not None:
                torch.nn.init.zeros_(
                    module.bias
                )


def learning_rate(
    epoch: int,
    epochs: int,
    peak: float,
    minimum: float,
    warmup: int,
) -> float:
    """Linear warm-up followed by cosine decay."""

    if epoch <= warmup:
        if warmup == 1:
            return peak

        progress = (
            (epoch - 1)
            / (warmup - 1)
        )

        return (
            minimum
            + (peak - minimum) * progress
        )

    progress = (
        (epoch - warmup)
        / (epochs - warmup)
    )

    cosine = 0.5 * (
        1.0
        + math.cos(
            math.pi * progress
        )
    )

    return (
        minimum
        + (peak - minimum) * cosine
    )


def resolve_configuration(
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    peak_lr: float | None = None,
    minimum_lr: float | None = None,
    warmup_epochs: int | None = None,
    schedule: str | None = None,
    adam_betas: tuple[float, float] | None = None,
    adam_eps: float | None = None,
    initialization: str | None = None,
) -> dict:
    """Resolve ADCANet training settings."""

    configuration = {
        "epochs": (
            DEFAULT_CONFIGURATION["epochs"]
            if epochs is None
            else epochs
        ),
        "batch_size": (
            DEFAULT_CONFIGURATION["batch_size"]
            if batch_size is None
            else batch_size
        ),
        "peak_lr": (
            DEFAULT_CONFIGURATION["peak_lr"]
            if peak_lr is None
            else peak_lr
        ),
        "minimum_lr": (
            DEFAULT_CONFIGURATION["minimum_lr"]
            if minimum_lr is None
            else minimum_lr
        ),
        "warmup_epochs": (
            DEFAULT_CONFIGURATION["warmup_epochs"]
            if warmup_epochs is None
            else warmup_epochs
        ),
        "schedule": (
            DEFAULT_CONFIGURATION["schedule"]
            if schedule is None
            else schedule
        ),
        "adam_betas": (
            DEFAULT_CONFIGURATION["adam_betas"]
            if adam_betas is None
            else adam_betas
        ),
        "adam_eps": (
            DEFAULT_CONFIGURATION["adam_eps"]
            if adam_eps is None
            else adam_eps
        ),
        "initialization": (
            DEFAULT_CONFIGURATION["initialization"]
            if initialization is None
            else initialization
        ),
    }

    if configuration["epochs"] <= 0:
        raise ValueError(
            "epochs must be positive."
        )

    if configuration["batch_size"] <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    if configuration["peak_lr"] <= 0:
        raise ValueError(
            "peak_lr must be positive."
        )

    if configuration["minimum_lr"] < 0:
        raise ValueError(
            "minimum_lr must be non-negative."
        )

    if (
        configuration["schedule"]
        != "warmup_cosine"
    ):
        raise ValueError(
            "ADCANet supports only "
            "'warmup_cosine'."
        )

    if not (
        0
        < configuration["warmup_epochs"]
        < configuration["epochs"]
    ):
        raise ValueError(
            "warmup_epochs must be positive "
            "and smaller than epochs."
        )

    betas = configuration["adam_betas"]

    if (
        not isinstance(betas, tuple)
        or len(betas) != 2
        or not all(
            0.0 <= beta < 1.0
            for beta in betas
        )
    ):
        raise ValueError(
            "adam_betas must be a tuple "
            "containing two values in [0, 1)."
        )

    if configuration["adam_eps"] <= 0:
        raise ValueError(
            "adam_eps must be positive."
        )

    return configuration


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: Adam,
    device: torch.device,
) -> dict:
    """Train ADCANet for one epoch."""

    model.train()

    total_mse = 0.0
    total_nmse = 0.0
    total_samples = 0

    for target in data_loader:
        target = target.to(
            device,
            non_blocking=True,
        )

        prediction = model(target)

        loss = F.mse_loss(
            prediction,
            target,
        )

        optimizer.zero_grad(
            set_to_none=True,
        )

        loss.backward()
        optimizer.step()

        current_batch_size = (
            target.shape[0]
        )

        total_mse += (
            loss.item()
            * current_batch_size
        )

        total_nmse += (
            per_sample_nmse(
                prediction.detach(),
                target,
            )
            .sum()
            .item()
        )

        total_samples += (
            current_batch_size
        )

    if total_samples == 0:
        raise ValueError(
            "Training data loader is empty."
        )

    return {
        "mse": (
            total_mse
            / total_samples
        ),
        "nmse": (
            total_nmse
            / total_samples
        ),
    }


def save_checkpoint(
    path: Path,
    state: dict,
) -> None:
    """Save a checkpoint atomically."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = (
        path.parent
        / f"{path.name}.tmp"
    )

    torch.save(
        state,
        temporary_path,
    )

    temporary_path.replace(path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Adam,
    expected_settings: dict,
) -> dict:
    """Load and validate an ADCANet checkpoint."""

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "settings",
        "epoch",
        "best_validation_nmse",
        "history",
        "model_state",
        "optimizer_state",
    }

    missing = required_keys.difference(
        checkpoint
    )

    if missing:
        raise ValueError(
            "Checkpoint is missing keys: "
            f"{sorted(missing)}"
        )

    if (
        checkpoint["settings"]
        != expected_settings
    ):
        raise ValueError(
            "Checkpoint settings do not match "
            "the requested ADCANet experiment."
        )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    return checkpoint


def train(
    data_root,
    output_root,
    *,
    scenario: str = "indoor",
    reduction: int = 16,
    seed: int = 1,
    epochs: int | None = None,
    batch_size: int | None = None,
    num_workers: int = 0,
    peak_lr: float | None = None,
    minimum_lr: float | None = None,
    warmup_epochs: int | None = None,
    schedule: str | None = None,
    adam_betas: tuple[float, float] | None = None,
    adam_eps: float | None = None,
    initialization: str | None = None,
    experiment_name: str = "stnet_frontend_ablation",
    resume: bool = True,
) -> dict:
    """Train ADCANet and select the best validation checkpoint."""

    if scenario not in {
        "indoor",
        "outdoor",
    }:
        raise ValueError(
            "scenario must be 'indoor' "
            "or 'outdoor'."
        )

    if reduction not in SUPPORTED_REDUCTIONS:
        raise ValueError(
            "reduction must be one of "
            f"{sorted(SUPPORTED_REDUCTIONS)}."
        )

    if num_workers < 0:
        raise ValueError(
            "num_workers must be non-negative."
        )

    if (
        not experiment_name
        or Path(experiment_name).name
        != experiment_name
        or experiment_name in {
            ".",
            "..",
        }
    ):
        raise ValueError(
            "experiment_name must be one "
            "non-empty path component."
        )

    configuration = resolve_configuration(
        epochs=epochs,
        batch_size=batch_size,
        peak_lr=peak_lr,
        minimum_lr=minimum_lr,
        warmup_epochs=warmup_epochs,
        schedule=schedule,
        adam_betas=adam_betas,
        adam_eps=adam_eps,
        initialization=initialization,
    )

    epochs = configuration["epochs"]
    batch_size = configuration["batch_size"]
    peak_lr = configuration["peak_lr"]
    minimum_lr = configuration["minimum_lr"]
    warmup_epochs = configuration[
        "warmup_epochs"
    ]
    schedule = configuration["schedule"]
    adam_betas = configuration["adam_betas"]
    adam_eps = configuration["adam_eps"]
    initialization = configuration[
        "initialization"
    ]

    set_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = ADCANet(
        reduction=reduction,
    )

    initialize_weights(
        model,
        initialization,
    )

    model = model.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=peak_lr,
        betas=adam_betas,
        eps=adam_eps,
    )

    settings = {
        "checkpoint_contract_version": 2,
        "model": "adcanet",
        "architecture": (
            "asymmetric_dilated_cnn_"
            "paper_lsa_paper_gsa"
        ),
        "scenario": scenario,
        "reduction": reduction,
        "latent_dim": 2048 // reduction,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "peak_lr": peak_lr,
        "minimum_lr": minimum_lr,
        "warmup_epochs": warmup_epochs,
        "learning_rate_schedule": schedule,
        "adam_betas": adam_betas,
        "adam_eps": adam_eps,
        "initialization": initialization,
        "loss": "mse",
        "experiment_name": experiment_name,
        "window_size": 8,
        "attention_heads": 4,
    }

    run_name = (
        f"{scenario}"
        f"_cr{reduction}"
        f"_seed{seed}"
        f"_{experiment_name}"
    )

    checkpoint_directory = (
        Path(output_root)
        / "checkpoints"
        / "adcanet"
        / run_name
    )

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    last_path = (
        checkpoint_directory
        / "last.pth"
    )

    best_path = (
        checkpoint_directory
        / "best.pth"
    )

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": (
            device.type == "cuda"
        ),
        "persistent_workers": (
            num_workers > 0
        ),
    }

    train_dataset = COST2100Dataset(
        data_root,
        scenario,
        "train",
    )

    validation_dataset = COST2100Dataset(
        data_root,
        scenario,
        "val",
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        **loader_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_options,
    )

    start_epoch = 1
    best_validation_nmse = float("inf")
    history = []

    if resume and last_path.is_file():
        checkpoint = load_checkpoint(
            last_path,
            model,
            optimizer,
            settings,
        )

        restore_random_states(
            checkpoint,
            train_generator,
        )

        start_epoch = (
            checkpoint["epoch"] + 1
        )

        best_validation_nmse = checkpoint[
            "best_validation_nmse"
        ]

        history = checkpoint[
            "history"
        ]

        print(
            "Resuming after epoch "
            f"{checkpoint['epoch']}."
        )

    print("Device:", device)
    print("Model: adcanet")
    print("Scenario:", scenario)
    print(
        "Compression ratio:",
        f"1/{reduction}",
    )
    print(
        "Latent dimension:",
        2048 // reduction,
    )
    print(
        "Parameters:",
        f"{count_parameters(model):,}",
    )
    print("Epochs:", epochs)
    print("Batch size:", batch_size)
    print(
        "Learning-rate schedule:",
        schedule,
    )
    print(
        "Initial learning rate:",
        learning_rate(
            1,
            epochs,
            peak_lr,
            minimum_lr,
            warmup_epochs,
        ),
    )
    print(
        "Peak learning rate:",
        peak_lr,
    )
    print(
        "Minimum learning rate:",
        minimum_lr,
    )
    print(
        "Warm-up epochs:",
        warmup_epochs,
    )
    print(
        "Adam betas:",
        adam_betas,
    )
    print(
        "Initialization:",
        initialization,
    )
    print(
        "Experiment:",
        experiment_name,
    )
    print(
        "Checkpoint directory:",
        checkpoint_directory,
    )

    if start_epoch > epochs:
        print(
            "Training is already complete."
        )

        return {
            "checkpoint_dir": (
                checkpoint_directory
            ),
            "best_validation_nmse": (
                best_validation_nmse
            ),
            "history": history,
        }

    for epoch in range(
        start_epoch,
        epochs + 1,
    ):
        # The same epoch always receives the same
        # training permutation, including after resume.
        train_generator.manual_seed(
            seed + epoch
        )

        current_lr = learning_rate(
            epoch,
            epochs,
            peak_lr,
            minimum_lr,
            warmup_epochs,
        )

        for parameter_group in (
            optimizer.param_groups
        ):
            parameter_group["lr"] = (
                current_lr
            )

        training_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )

        validation_nmse = evaluate(
            model,
            validation_loader,
            device,
        )

        improved = (
            validation_nmse
            < best_validation_nmse
        )

        if improved:
            best_validation_nmse = (
                validation_nmse
            )

        history.append({
            "epoch": epoch,
            "train_mse": (
                training_metrics["mse"]
            ),
            "train_nmse": (
                training_metrics["nmse"]
            ),
            "validation_nmse": (
                validation_nmse
            ),
            "learning_rate": (
                current_lr
            ),
        })

        state = {
            "settings": settings,
            "epoch": epoch,
            "best_validation_nmse": (
                best_validation_nmse
            ),
            "history": history,
            "model_state": (
                model.state_dict()
            ),
            "optimizer_state": (
                optimizer.state_dict()
            ),
        }

        state.update(
            capture_random_states(
                train_generator
            )
        )

        save_checkpoint(
            last_path,
            state,
        )

        if improved:
            save_checkpoint(
                best_path,
                state,
            )

        message = (
            f"Epoch {epoch:04d}/{epochs} | "
            f"train "
            f"{nmse_db(training_metrics['nmse']):.3f} dB | "
            f"val "
            f"{nmse_db(validation_nmse):.3f} dB | "
            f"lr {current_lr:.2e}"
        )

        if improved:
            message += " | new best"

        print(
            message,
            flush=True,
        )

    return {
        "checkpoint_dir": (
            checkpoint_directory
        ),
        "best_validation_nmse": (
            best_validation_nmse
        ),
        "history": history,
    }

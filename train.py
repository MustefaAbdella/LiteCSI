"""Train CRNet, LiteCSI, and DCANet on COST2100."""

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

from data import COST2100Dataset
from evaluate import count_parameters, evaluate, nmse_db, per_sample_nmse
from models import (
    CRNetPublished,
    DCANet,
    DCANetBaseline1,
    LiteCSI,
)


REDUCTIONS = {4, 8, 16, 32, 64}

MODELS = {
    "crnet": (CRNetPublished, "crnet_published"),
    "dcanet": (DCANet, "dcanet"),
    "dcanet_baseline1": (
        DCANetBaseline1,
        "dcanet_baseline1",
    ),
    "litecsi": (LiteCSI, "litecsi"),
}

TRAINING_PROFILES = {
    "crnet": {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
    },
    "dcanet_baseline1": {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
    },
    "litecsi": {
        "epochs": 2500,
        "batch_size": 200,
        "peak_lr": 2e-3,
        "minimum_lr": 5e-5,
        "warmup_epochs": 30,
        "schedule": "warmup_cosine",
        "adam_betas": (0.9, 0.999),
    },
    "dcanet": {
        "epochs": 1000,
        "batch_size": 200,
        "peak_lr": 1e-3,
        "minimum_lr": 1e-3,
        "warmup_epochs": 0,
        "schedule": "constant",
        "adam_betas": (0.5, 0.999),
    },
}


def set_seed(seed):
    """Set reproducible random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def initialize_weights(model, method):
    """Initialize convolutional and fully connected layers."""

    if method is None:
        return

    if method != "xavier_uniform":
        raise ValueError(
            "initialization must be None or 'xavier_uniform'."
        )

    for module in model.modules():
        if isinstance(
            module,
            (torch.nn.Conv2d, torch.nn.Linear),
        ):
            torch.nn.init.xavier_uniform_(
                module.weight
            )

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)


def learning_rate(epoch, epochs, peak, minimum, warmup):
    """Linear warm-up followed by epoch-wise cosine decay."""

    if epoch <= warmup:
        if warmup == 1:
            return peak

        progress = (epoch - 1) / (warmup - 1)
        return minimum + (peak - minimum) * progress

    progress = (epoch - warmup) / (epochs - warmup)
    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return minimum + (peak - minimum) * cosine


def training_configuration(
    model_name,
    *,
    epochs=None,
    batch_size=None,
    peak_lr=None,
    minimum_lr=None,
    warmup_epochs=None,
    schedule=None,
    adam_betas=None,
):
    """Resolve model-specific training defaults."""

    if model_name not in TRAINING_PROFILES:
        raise ValueError(
            "model_name must be 'crnet', 'dcanet', "
            "'dcanet_baseline1', or 'litecsi'."
        )

    profile = TRAINING_PROFILES[model_name]

    return {
        "epochs": (
            profile["epochs"]
            if epochs is None
            else epochs
        ),
        "batch_size": (
            profile["batch_size"]
            if batch_size is None
            else batch_size
        ),
        "peak_lr": (
            profile["peak_lr"]
            if peak_lr is None
            else peak_lr
        ),
        "minimum_lr": (
            profile["minimum_lr"]
            if minimum_lr is None
            else minimum_lr
        ),
        "warmup_epochs": (
            profile["warmup_epochs"]
            if warmup_epochs is None
            else warmup_epochs
        ),
        "schedule": (
            profile["schedule"]
            if schedule is None
            else schedule
        ),
        "adam_betas": (
            profile["adam_betas"]
            if adam_betas is None
            else adam_betas
        ),
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
):
    """Run one training epoch."""

    model.train()

    mse_sum = 0.0
    nmse_sum = 0.0
    samples = 0

    for target in loader:
        target = target.to(
            device,
            non_blocking=True,
        )

        prediction = model(target)
        loss = F.mse_loss(
            prediction,
            target,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = target.shape[0]

        mse_sum += loss.item() * batch_size
        nmse_sum += per_sample_nmse(
            prediction.detach(),
            target,
        ).sum().item()
        samples += batch_size

    return {
        "mse": mse_sum / samples,
        "nmse": nmse_sum / samples,
    }


def save_checkpoint(path, state):
    """Save a checkpoint atomically."""

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(
    path,
    model,
    optimizer,
    settings,
    device,
):
    """Load a checkpoint after validating its settings."""

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    if checkpoint["settings"] != settings:
        raise ValueError(
            "Checkpoint settings do not match this experiment."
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
    model_name="crnet",
    scenario="indoor",
    reduction=16,
    seed=1,
    epochs=None,
    batch_size=None,
    num_workers=0,
    peak_lr=None,
    minimum_lr=None,
    warmup_epochs=None,
    schedule=None,
    adam_betas=None,
    initialization=None,
    experiment_name=None,
    resume=True,
):
    """Train one model and select its best validation checkpoint."""

    if model_name not in MODELS:
        raise ValueError(
            "model_name must be 'crnet', 'dcanet', "
            "'dcanet_baseline1', or 'litecsi'."
        )

    if reduction not in REDUCTIONS:
        raise ValueError(
            "reduction must be 4, 8, 16, 32, or 64."
        )

    configuration = training_configuration(
        model_name,
        epochs=epochs,
        batch_size=batch_size,
        peak_lr=peak_lr,
        minimum_lr=minimum_lr,
        warmup_epochs=warmup_epochs,
        schedule=schedule,
        adam_betas=adam_betas,
    )

    epochs = configuration["epochs"]
    batch_size = configuration["batch_size"]
    peak_lr = configuration["peak_lr"]
    minimum_lr = configuration["minimum_lr"]
    warmup_epochs = configuration["warmup_epochs"]
    schedule = configuration["schedule"]
    adam_betas = configuration["adam_betas"]

    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if peak_lr <= 0:
        raise ValueError("peak_lr must be positive.")

    if (
        not isinstance(adam_betas, tuple)
        or len(adam_betas) != 2
        or not all(0.0 <= beta < 1.0 for beta in adam_betas)
    ):
        raise ValueError(
            "adam_betas must contain two values in [0, 1)."
        )

    if experiment_name is not None:
        if (
            not experiment_name
            or Path(experiment_name).name != experiment_name
            or experiment_name in {".", ".."}
        ):
            raise ValueError(
                "experiment_name must be a single non-empty "
                "path component."
            )

    if schedule == "warmup_cosine":
        if minimum_lr < 0:
            raise ValueError(
                "minimum_lr must be non-negative."
            )

        if not 0 < warmup_epochs < epochs:
            raise ValueError(
                "warmup_epochs must be positive and "
                "smaller than epochs."
            )

    elif schedule != "constant":
        raise ValueError(
            f"Unsupported learning-rate schedule: {schedule}"
        )

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_class, checkpoint_model = MODELS[model_name]
    model = model_class(reduction)
    initialize_weights(model, initialization)
    model = model.to(device)

    adam_eps = 1e-8

    optimizer = Adam(
        model.parameters(),
        lr=peak_lr,
        betas=adam_betas,
        eps=adam_eps,
    )

    settings = {
        "model": checkpoint_model,
        "scenario": scenario,
        "reduction": reduction,
        "latent_dim": 2048 // reduction,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "peak_lr": peak_lr,
        "minimum_lr": minimum_lr,
        "warmup_epochs": warmup_epochs,
    }

    # Preserve compatibility for existing unnamed experiments.
    if model_name in {"dcanet", "dcanet_baseline1"}:
        settings.update({
            "learning_rate_schedule": schedule,
            "adam_betas": adam_betas,
        })

    run_name = f"{scenario}_cr{reduction}_seed{seed}"

    if experiment_name is not None:
        settings.update({
            "checkpoint_contract_version": 1,
            "experiment_name": experiment_name,
            "learning_rate_schedule": schedule,
            "adam_betas": adam_betas,
            "adam_eps": adam_eps,
            "initialization": initialization,
            "loss": "mse",
        })
        run_name = f"{run_name}_{experiment_name}"

    checkpoint_dir = (
        Path(output_root)
        / "checkpoints"
        / model_name
        / run_name
    )
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }

    train_generator = torch.Generator()

    train_loader = DataLoader(
        COST2100Dataset(
            data_root,
            scenario,
            "train",
        ),
        shuffle=True,
        generator=train_generator,
        **loader_options,
    )

    validation_loader = DataLoader(
        COST2100Dataset(
            data_root,
            scenario,
            "val",
        ),
        shuffle=False,
        **loader_options,
    )

    last_path = checkpoint_dir / "last.pth"
    best_path = checkpoint_dir / "best.pth"

    start_epoch = 1
    best_nmse = float("inf")
    history = []

    if resume and last_path.is_file():
        checkpoint = load_checkpoint(
            last_path,
            model,
            optimizer,
            settings,
            device,
        )

        start_epoch = checkpoint["epoch"] + 1
        best_nmse = checkpoint[
            "best_validation_nmse"
        ]
        history = checkpoint["history"]

        print(
            f"Resuming after epoch "
            f"{checkpoint['epoch']}."
        )

    print("Device:", device)
    print("Model:", checkpoint_model)
    print("Scenario:", scenario)
    print("Compression ratio:", f"1/{reduction}")
    print("Latent dimension:", 2048 // reduction)
    print(
        "Parameters:",
        f"{count_parameters(model):,}",
    )
    print("Epochs:", epochs)
    print("Batch size:", batch_size)
    initial_lr = (
        peak_lr
        if schedule == "constant"
        else learning_rate(
            1,
            epochs,
            peak_lr,
            minimum_lr,
            warmup_epochs,
        )
    )

    print("Learning-rate schedule:", schedule)
    print("Initial learning rate:", initial_lr)
    print("Peak learning rate:", peak_lr)
    print("Minimum learning rate:", minimum_lr)
    print("Warm-up epochs:", warmup_epochs)
    print("Adam betas:", adam_betas)
    print("Initialization:", initialization or "model default")
    print("Experiment:", experiment_name or "default")
    print(
        "Checkpoint directory:",
        checkpoint_dir,
    )

    for epoch in range(
        start_epoch,
        epochs + 1,
    ):
        # Each epoch receives the same shuffle after resuming.
        train_generator.manual_seed(
            seed + epoch
        )

        if schedule == "constant":
            lr = peak_lr
        else:
            lr = learning_rate(
                epoch,
                epochs,
                peak_lr,
                minimum_lr,
                warmup_epochs,
            )

        for group in optimizer.param_groups:
            group["lr"] = lr

        training = train_one_epoch(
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

        improved = validation_nmse < best_nmse
        best_nmse = min(
            best_nmse,
            validation_nmse,
        )

        history.append({
            "epoch": epoch,
            "train_mse": training["mse"],
            "train_nmse": training["nmse"],
            "validation_nmse": validation_nmse,
            "learning_rate": lr,
        })

        state = {
            "settings": settings,
            "epoch": epoch,
            "best_validation_nmse": best_nmse,
            "history": history,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }

        save_checkpoint(
            last_path,
            state,
        )

        if improved:
            save_checkpoint(
                best_path,
                state,
            )

        print(
            f"Epoch {epoch:04d}/{epochs} | "
            f"train "
            f"{nmse_db(training['nmse']):.3f} dB | "
            f"val "
            f"{nmse_db(validation_nmse):.3f} dB | "
            f"lr {lr:.2e}"
        )

    return {
        "checkpoint_dir": checkpoint_dir,
        "best_validation_nmse": best_nmse,
        "history": history,
    }

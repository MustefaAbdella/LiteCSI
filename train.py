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
    LiteCSI,
)


REDUCTIONS = {4, 8, 16, 32, 64}

MODELS = {
    "crnet": (CRNetPublished, "crnet_published"),
    "dcanet": (DCANet, "dcanet"),
    "litecsi": (LiteCSI, "litecsi"),
}


def set_seed(seed):
    """Set reproducible random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def learning_rate(epoch, epochs, peak, minimum, warmup):
    """Linear warm-up followed by epoch-wise cosine decay."""

    if epoch <= warmup:
        return peak * epoch / warmup

    progress = (epoch - warmup) / (epochs - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

    return minimum + (peak - minimum) * cosine


def train_one_epoch(model, loader, optimizer, device):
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
        loss = F.mse_loss(prediction, target)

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
    epochs=2500,
    batch_size=200,
    num_workers=0,
    peak_lr=2e-3,
    minimum_lr=5e-5,
    warmup_epochs=30,
    resume=True,
):
    """Train one model and select its best validation checkpoint."""

    if model_name not in MODELS:
        raise ValueError(
            "model_name must be 'crnet', 'dcanet', or 'litecsi'."
        )

    if reduction not in REDUCTIONS:
        raise ValueError(
            "reduction must be 4, 8, 16, 32, or 64."
        )

    if warmup_epochs >= epochs:
        raise ValueError(
            "warmup_epochs must be smaller than epochs."
        )

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_class, checkpoint_model = MODELS[model_name]

    model = model_class(reduction).to(device)
    optimizer = Adam(
        model.parameters(),
        lr=peak_lr,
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

    checkpoint_dir = (
        Path(output_root)
        / "checkpoints"
        / model_name
        / f"{scenario}_cr{reduction}_seed{seed}"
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
    print(
        "Checkpoint directory:",
        checkpoint_dir,
    )

    for epoch in range(
        start_epoch,
        epochs + 1,
    ):
        # The same epoch receives the same shuffle order
        # before and after a runtime interruption.
        train_generator.manual_seed(
            seed + epoch
        )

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

"""Training for published CRNet baselines."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from data import COST2100Dataset
from evaluate import count_parameters, evaluate, nmse_db, per_sample_nmse
from models import CRNetPublished


REDUCTIONS = {4, 8, 16, 32, 64}


def set_seed(seed):
    """Set reproducible random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def learning_rate(epoch, epochs, peak_lr, minimum_lr, warmup_epochs):
    """Thirty-epoch warm-up followed by cosine decay."""

    if epoch <= warmup_epochs:
        return peak_lr * epoch / warmup_epochs

    progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)

    return minimum_lr + 0.5 * (peak_lr - minimum_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def train_one_epoch(model, data_loader, optimizer, device):
    """Train for one epoch and return MSE and linear NMSE."""

    model.train()
    loss_function = nn.MSELoss()

    total_loss = 0.0
    total_nmse = 0.0
    total_samples = 0

    for target in data_loader:
        target = target.to(device, non_blocking=True)
        prediction = model(target)
        loss = loss_function(prediction, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = target.shape[0]
        total_loss += loss.item() * batch_size
        total_nmse += per_sample_nmse(
            prediction.detach(),
            target,
        ).sum().item()
        total_samples += batch_size

    return {
        "mse": total_loss / total_samples,
        "nmse": total_nmse / total_samples,
    }


def save_checkpoint(path, state):
    """Save a checkpoint atomically."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, settings, device):
    """Restore a checkpoint after verifying its experiment settings."""

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    if checkpoint["settings"] != settings:
        raise ValueError(
            "Checkpoint settings do not match this experiment."
        )

    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    return checkpoint


def train(
    data_root,
    output_root,
    *,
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
    """Train one published CRNet compression-ratio baseline."""

    if reduction not in REDUCTIONS:
        raise ValueError(
            "reduction must be one of 4, 8, 16, 32, or 64."
        )

    if warmup_epochs >= epochs:
        raise ValueError("warmup_epochs must be smaller than epochs.")

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    settings = {
        "model": "crnet_published",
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
        / "crnet"
        / f"{scenario}_cr{reduction}_seed{seed}"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_data = COST2100Dataset(data_root, scenario, "train")
    validation_data = COST2100Dataset(data_root, scenario, "val")

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        train_data,
        shuffle=True,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_data,
        shuffle=False,
        **loader_options,
    )

    model = CRNetPublished(reduction).to(device)
    optimizer = Adam(model.parameters(), lr=peak_lr)

    start_epoch = 1
    best_validation_nmse = float("inf")
    history = []

    last_path = checkpoint_dir / "last.pth"
    best_path = checkpoint_dir / "best.pth"

    if resume and last_path.is_file():
        checkpoint = load_checkpoint(
            last_path,
            model,
            optimizer,
            settings,
            device,
        )
        start_epoch = checkpoint["epoch"] + 1
        best_validation_nmse = checkpoint["best_validation_nmse"]
        history = checkpoint["history"]

        print(f"Resuming after epoch {checkpoint['epoch']}.")

    print("Device:", device)
    print("Scenario:", scenario)
    print("Compression ratio:", f"1/{reduction}")
    print("Latent dimension:", 2048 // reduction)
    print("Parameters:", f"{count_parameters(model):,}")
    print("Checkpoint directory:", checkpoint_dir)

    for epoch in range(start_epoch, epochs + 1):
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

        improved = validation_nmse < best_validation_nmse

        if improved:
            best_validation_nmse = validation_nmse

        history.append(
            {
                "epoch": epoch,
                "train_mse": training["mse"],
                "train_nmse": training["nmse"],
                "validation_nmse": validation_nmse,
                "learning_rate": lr,
            }
        )

        state = {
            "settings": settings,
            "epoch": epoch,
            "best_validation_nmse": best_validation_nmse,
            "history": history,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }

        save_checkpoint(last_path, state)

        if improved:
            save_checkpoint(best_path, state)

        print(
            f"Epoch {epoch:04d}/{epochs} | "
            f"train {nmse_db(training['nmse']):.3f} dB | "
            f"val {nmse_db(validation_nmse):.3f} dB | "
            f"lr {lr:.2e}"
        )

    return {
        "checkpoint_dir": checkpoint_dir,
        "best_validation_nmse": best_validation_nmse,
        "history": history,
    }

"""Train DCANet Baseline1 without ADCB."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_dcanet_baseline1 import COST2100Dataset
from evaluate_dcanet_baseline1 import evaluate, nmse_db, per_sample_nmse
from models.dcanet_baseline1 import DCANetBaseline1


def initialize_weights(model, method):
    if method is None:
        return
    if method != "xavier_uniform":
        raise ValueError("Unsupported initialization.")

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def learning_rate(epoch, epochs, peak, minimum, warmup):
    if epoch <= warmup:
        if warmup == 1:
            return peak
        progress = (epoch - 1) / (warmup - 1)
        return minimum + (peak - minimum) * progress

    progress = (epoch - warmup) / (epochs - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum + (peak - minimum) * cosine


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(
    data_root,
    output_root,
    *,
    scenario="indoor",
    reduction=8,
    seed=1,
    epochs=2500,
    batch_size=200,
    num_workers=0,
    peak_lr=2e-3,
    minimum_lr=5e-5,
    warmup_epochs=30,
    adam_betas=(0.9, 0.999),
    initialization="xavier_uniform",
    experiment_name="no_adcb",
    resume=True,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    settings = {
        "model": "dcanet_baseline1",
        "architecture": "dcanet_without_adcb",
        "scenario": scenario,
        "reduction": reduction,
        "latent_dim": 2048 // reduction,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "schedule": "warmup_cosine",
        "peak_lr": peak_lr,
        "minimum_lr": minimum_lr,
        "warmup_epochs": warmup_epochs,
        "adam_betas": adam_betas,
        "initialization": initialization,
        "experiment_name": experiment_name,
    }

    checkpoint_dir = (
        Path(output_root)
        / "checkpoints"
        / "dcanet_baseline1"
        / f"{scenario}_cr{reduction}_seed{seed}_{experiment_name}"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pth"
    last_path = checkpoint_dir / "last.pth"

    generator = torch.Generator()
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
    }

    train_loader = DataLoader(
        COST2100Dataset(data_root, scenario, "train"),
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(
        COST2100Dataset(data_root, scenario, "val"),
        shuffle=False,
        **loader_options,
    )

    model = DCANetBaseline1(reduction).cuda()
    initialize_weights(model, initialization)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=minimum_lr,
        betas=adam_betas,
        eps=1e-8,
    )

    start_epoch = 1
    best_nmse = float("inf")
    history = []

    if resume and last_path.is_file():
        checkpoint = torch.load(
            last_path, map_location="cpu", weights_only=False
        )
        if checkpoint["settings"] != settings:
            raise ValueError("Resume settings differ from the saved run.")

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_nmse = checkpoint["best_validation_nmse"]
        history = checkpoint["history"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        print(f"Resuming after epoch {start_epoch - 1}.")

    elif not resume and (best_path.exists() or last_path.exists()):
        raise FileExistsError("Use a new experiment name for a fresh run.")

    print("Device: cuda")
    print(f"Scenario: {scenario} | Compression ratio: 1/{reduction}")
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    print("Checkpoint directory:", checkpoint_dir)

    for epoch in range(start_epoch, epochs + 1):
        lr = learning_rate(
            epoch, epochs, peak_lr, minimum_lr, warmup_epochs
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        generator.manual_seed(seed + epoch)
        model.train()
        train_nmse_sum = 0.0
        sample_count = 0

        for inputs in train_loader:
            inputs = inputs.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            reconstructions = model(inputs)
            loss = nn.functional.mse_loss(reconstructions, inputs)
            loss.backward()
            optimizer.step()

            train_nmse_sum += per_sample_nmse(
                reconstructions.detach(), inputs
            ).double().sum().item()
            sample_count += inputs.shape[0]

        train_nmse = train_nmse_sum / sample_count
        validation = evaluate(model, val_loader)
        improved = validation["nmse_linear"] < best_nmse
        best_nmse = min(best_nmse, validation["nmse_linear"])

        history.append({
            "epoch": epoch,
            "learning_rate": lr,
            "train_nmse_linear": train_nmse,
            "validation_nmse_linear": validation["nmse_linear"],
        })

        state = {
            "epoch": epoch,
            "settings": settings,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_validation_nmse": best_nmse,
            "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all(),
        }
        save_checkpoint(state, last_path)
        if improved:
            save_checkpoint(state, best_path)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train {nmse_db(train_nmse):.3f} dB | "
            f"val {validation['nmse_db']:.3f} dB | "
            f"lr {lr:.2e}"
        )

    return {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_validation_nmse_db": nmse_db(best_nmse),
    }

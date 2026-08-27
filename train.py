"""Train CRNet-Control on the indoor COST2100 dataset."""

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import COST2100Dataset, load_standardizer
from evaluate import evaluate, nmse_db, per_sample_nmse
from models import CRNetControl


# CRNet-Control experiment settings
SCENARIO = "indoor"
REDUCTION = 16
SEED = 1

EPOCHS = 1000
BATCH_SIZE = 200
NUM_WORKERS = 0

PEAK_LR = 1e-3
START_LR = 5e-5
MIN_LR = 5e-6
WARMUP_EPOCHS = 30

SOURCE_OFFSET = 0.5
NORMALIZATION_FILE = "metadata/normalization_stats.json"
CHECKPOINT_DIR = "checkpoints/crnet_control/indoor_cr16_seed1"


SETTINGS = {
    "scenario": SCENARIO,
    "reduction": REDUCTION,
    "seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "peak_lr": PEAK_LR,
    "start_lr": START_LR,
    "minimum_lr": MIN_LR,
    "warmup_epochs": WARMUP_EPOCHS,
    "source_offset": SOURCE_OFFSET,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_scheduler(optimizer, steps_per_epoch):
    """Linear warm-up followed by cosine decay."""

    warmup_steps = WARMUP_EPOCHS * steps_per_epoch
    total_steps = EPOCHS * steps_per_epoch

    start_factor = START_LR / PEAK_LR
    minimum_factor = MIN_LR / PEAK_LR

    def learning_rate_factor(step):
        if step <= warmup_steps:
            progress = step / warmup_steps
            return start_factor + (
                1.0 - start_factor
            ) * progress

        progress = (
            (step - warmup_steps)
            / (total_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return minimum_factor + (
            1.0 - minimum_factor
        ) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        learning_rate_factor,
    )


def train_one_epoch(
    model,
    loader,
    standardizer,
    optimizer,
    scheduler,
    device,
):
    model.train()

    nmse_sum = 0.0
    sample_count = 0

    for target in loader:
        target = target.to(device)

        optimizer.zero_grad(set_to_none=True)

        prediction = model(target)
        loss = per_sample_nmse(
            prediction,
            target,
            standardizer,
            SOURCE_OFFSET,
        ).mean()

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss."
            )

        loss.backward()
        optimizer.step()
        scheduler.step()

        batch_size = target.size(0)
        nmse_sum += loss.detach().item() * batch_size
        sample_count += batch_size

    return nmse_sum / sample_count


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_nmse,
    history,
):
    """Atomically save a resumable checkpoint."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")

    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_nmse": best_nmse,
            "history": history,
            "settings": SETTINGS,
        },
        temporary_path,
    )

    os.replace(temporary_path, path)


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    device,
):
    """Restore model and training state."""

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    if checkpoint["settings"] != SETTINGS:
        raise ValueError(
            "Checkpoint settings do not match train.py."
        )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])

    return checkpoint


def train(resume=None):
    set_seed(SEED)

    data_root = Path(
        os.environ["LITECSI_COST2100_ROOT"]
    )
    output_root = Path(
        os.environ["LITECSI_OUTPUT_ROOT"]
    )

    standardizer = load_standardizer(
        data_root / NORMALIZATION_FILE,
        SCENARIO,
    )

    train_data = COST2100Dataset(
        data_root,
        SCENARIO,
        "train",
        standardizer,
    )
    validation_data = COST2100Dataset(
        data_root,
        SCENARIO,
        "val",
        standardizer,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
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

    model = CRNetControl(REDUCTION).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=PEAK_LR,
    )
    scheduler = make_scheduler(
        optimizer,
        len(train_loader),
    )

    checkpoint_dir = output_root / CHECKPOINT_DIR
    start_epoch = 0
    best_nmse = float("inf")
    history = []

    if resume is not None:
        checkpoint = load_checkpoint(
            Path(resume),
            model,
            optimizer,
            scheduler,
            device,
        )

        start_epoch = checkpoint["epoch"] + 1
        best_nmse = checkpoint["best_nmse"]
        history = checkpoint["history"]

    print(f"Device: {device}")
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(validation_data)}")

    for epoch in range(start_epoch, EPOCHS):
        training_nmse = train_one_epoch(
            model,
            train_loader,
            standardizer,
            optimizer,
            scheduler,
            device,
        )

        validation = evaluate(
            model,
            validation_loader,
            standardizer,
            device,
            SOURCE_OFFSET,
        )
        validation_nmse = validation["nmse"]

        history.append(
            {
                "epoch": epoch + 1,
                "train_nmse": training_nmse,
                "validation_nmse": validation_nmse,
                "learning_rate": (
                    optimizer.param_groups[0]["lr"]
                ),
            }
        )

        if validation_nmse < best_nmse:
            best_nmse = validation_nmse

            save_checkpoint(
                checkpoint_dir / "best.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                best_nmse,
                history,
            )

        save_checkpoint(
            checkpoint_dir / "last.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best_nmse,
            history,
        )

        print(
            f"Epoch {epoch + 1:04d}/{EPOCHS} | "
            f"train {nmse_db(training_nmse):.3f} dB | "
            f"val {validation['nmse_db']:.3f} dB | "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        help="Path to last.pth",
    )
    arguments = parser.parse_args()

    train(arguments.resume)

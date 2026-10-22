"""Test-set evaluation for DCANet Baseline1."""

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_dcanet_baseline1 import COST2100Dataset
from evaluate_dcanet_baseline1 import evaluate, nmse_db
from models.dcanet_baseline1 import DCANetBaseline1


def run_test(
    data_root,
    output_root,
    *,
    scenario="indoor",
    reduction=8,
    seed=1,
    experiment_name="no_adcb",
    batch_size=200,
):
    output_root = Path(output_root)
    run_name = f"{scenario}_cr{reduction}_seed{seed}_{experiment_name}"
    checkpoint_dir = (
        output_root / "checkpoints" / "dcanet_baseline1" / run_name
    )

    best_path = checkpoint_dir / "best.pth"
    checkpoint = torch.load(
        best_path, map_location="cpu", weights_only=False
    )

    expected = {
        "model": "dcanet_baseline1",
        "architecture": "dcanet_without_adcb",
        "scenario": scenario,
        "reduction": reduction,
        "seed": seed,
        "experiment_name": experiment_name,
    }
    for key, value in expected.items():
        if checkpoint["settings"].get(key) != value:
            raise ValueError(f"Checkpoint setting mismatch: {key}")

    model = DCANetBaseline1(reduction).cuda()
    model.load_state_dict(checkpoint["model_state"])

    loader = DataLoader(
        COST2100Dataset(data_root, scenario, "test"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    metrics = evaluate(model, loader)

    last_checkpoint = torch.load(
        checkpoint_dir / "last.pth",
        map_location="cpu",
        weights_only=False,
    )
    best_validation = checkpoint["best_validation_nmse"]

    record = {
        **expected,
        "latent_dimension": 2048 // reduction,
        "checkpoint": str(best_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "last_completed_epoch": last_checkpoint["epoch"],
        "best_validation_nmse_linear": best_validation,
        "best_validation_nmse_db": nmse_db(best_validation),
        "test_samples": metrics["samples"],
        "test_mse": metrics["mse"],
        "test_nmse_linear": metrics["nmse_linear"],
        "test_nmse_db": metrics["nmse_db"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    results_dir = output_root / "results" / "dcanet_baseline1"
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{run_name}_best_test.json"
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(json.dumps(record, indent=2))
    print("Saved test record:", result_path)

    return record

"""Essential tests for controlled training behavior."""

import pytest
import torch

from datasets import ChannelStandardizer
from evaluation import mean_nmse, per_sample_nmse
from training.losses import PhysicalDomainNMSELoss


def _standardizer():
    return ChannelStandardizer(
        mean=[0.5, 0.5],
        std=[0.02, 0.03],
    )


def test_training_loss_matches_evaluation_metric():
    standardizer = _standardizer()
    loss_function = PhysicalDomainNMSELoss(standardizer)

    target = torch.randn(4, 2, 8, 8)
    prediction = target + 0.1

    loss = loss_function(prediction, target)

    expected = mean_nmse(
        per_sample_nmse(
            prediction=prediction,
            target=target,
            standardizer=standardizer,
        )
    )

    assert torch.allclose(
        loss,
        expected,
        atol=1e-7,
        rtol=0.0,
    )


def test_training_loss_backward_is_finite():
    standardizer = _standardizer()
    loss_function = PhysicalDomainNMSELoss(standardizer)

    target = torch.randn(4, 2, 8, 8)

    prediction = (
        target + 0.1 * torch.randn_like(target)
    ).requires_grad_()

    loss = loss_function(prediction, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_zero_energy_target_is_rejected():
    standardizer = _standardizer()
    loss_function = PhysicalDomainNMSELoss(standardizer)

    # Standardized zero corresponds to source CSI value 0.5,
    # which becomes zero after source-offset removal.
    zero_target = torch.zeros(2, 2, 8, 8)
    prediction = torch.zeros_like(zero_target)

    with pytest.raises(
        ValueError,
        match="zero-energy target",
    ):
        loss_function(prediction, zero_target)


from torch import nn

from training.optimization import (
    build_lr_scheduler,
    build_optimizer,
)


def test_adam_optimizer_contract():
    model = nn.Linear(4, 2)

    optimizer = build_optimizer(
        model,
        {
            "name": "adam",
            "learning_rate_peak": 1e-3,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
        },
    )

    group = optimizer.param_groups[0]

    assert group["lr"] == pytest.approx(1e-3)
    assert group["betas"] == pytest.approx((0.9, 0.999))
    assert group["eps"] == pytest.approx(1e-8)
    assert group["weight_decay"] == pytest.approx(0.0)


def test_warmup_cosine_schedule_contract():
    model = nn.Linear(4, 2)

    optimizer = build_optimizer(
        model,
        {
            "name": "adam",
            "learning_rate_peak": 1e-3,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
        },
    )

    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        config={
            "name": "warmup_cosine",
            "warmup_epochs": 1,
            "learning_rate_start": 5e-5,
            "learning_rate_minimum": 5e-6,
        },
        total_epochs=4,
        steps_per_epoch=2,
    )

    total_steps = 8
    warmup_steps = 2

    learning_rates = [
        optimizer.param_groups[0]["lr"]
    ]

    for _ in range(total_steps):
        optimizer.zero_grad()

        loss = model(torch.ones(1, 4)).sum()
        loss.backward()

        optimizer.step()
        scheduler.step()

        learning_rates.append(
            optimizer.param_groups[0]["lr"]
        )

    assert learning_rates[0] == pytest.approx(5e-5)
    assert learning_rates[warmup_steps] == pytest.approx(1e-3)
    assert learning_rates[-1] == pytest.approx(5e-6)

    assert all(
        left <= right
        for left, right in zip(
            learning_rates[:warmup_steps],
            learning_rates[1:warmup_steps + 1],
        )
    )

    assert all(
        left >= right
        for left, right in zip(
            learning_rates[warmup_steps:],
            learning_rates[warmup_steps + 1:],
        )
    )


from torch.utils.data import DataLoader, TensorDataset

from training.engine import (
    train_one_epoch,
    validate_one_epoch,
)


def test_training_engine_updates_model_and_scheduler():
    torch.manual_seed(1)

    source = torch.randn(5, 2, 8, 8)
    loader = DataLoader(
        TensorDataset(source),
        batch_size=2,
        shuffle=False,
    )

    model = nn.Conv2d(2, 2, kernel_size=1)
    standardizer = _standardizer()
    loss_function = PhysicalDomainNMSELoss(standardizer)

    optimizer = build_optimizer(
        model,
        {
            "name": "adam",
            "learning_rate_peak": 1e-3,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
        },
    )

    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        config={
            "name": "warmup_cosine",
            "warmup_epochs": 1,
            "learning_rate_start": 5e-5,
            "learning_rate_minimum": 5e-6,
        },
        total_epochs=2,
        steps_per_epoch=len(loader),
    )

    weight_before = model.weight.detach().clone()

    result = train_one_epoch(
        model=model,
        data_loader=loader,
        loss_function=loss_function,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
    )

    assert result["samples"] == 5
    assert result["batches"] == 3
    assert result["nmse_linear"] >= 0.0
    assert result["learning_rate"] == pytest.approx(1e-3)

    assert not torch.equal(
        weight_before,
        model.weight.detach(),
    )


def test_validation_engine_is_sample_weighted_and_read_only():
    torch.manual_seed(1)

    source = torch.randn(5, 2, 8, 8)
    loader = DataLoader(
        TensorDataset(source),
        batch_size=2,
        shuffle=False,
    )

    model = nn.Conv2d(2, 2, kernel_size=1)
    standardizer = _standardizer()
    loss_function = PhysicalDomainNMSELoss(standardizer)

    weight_before = model.weight.detach().clone()

    result = validate_one_epoch(
        model=model,
        data_loader=loader,
        loss_function=loss_function,
        device=torch.device("cpu"),
    )

    assert result["samples"] == 5
    assert result["batches"] == 3
    assert result["nmse_linear"] >= 0.0

    assert torch.equal(
        weight_before,
        model.weight.detach(),
    )


from training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
)


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(1)

    model = nn.Linear(4, 2)

    optimizer = build_optimizer(
        model,
        {
            "name": "adam",
            "learning_rate_peak": 1e-3,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
        },
    )

    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        config={
            "name": "warmup_cosine",
            "warmup_epochs": 1,
            "learning_rate_start": 5e-5,
            "learning_rate_minimum": 5e-6,
        },
        total_epochs=2,
        steps_per_epoch=2,
    )

    loss = model(torch.ones(1, 4)).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

    expected_weight = model.weight.detach().clone()
    expected_scheduler_epoch = scheduler.last_epoch

    config = {
        "experiment": {"id": "checkpoint_test"},
        "training": {"epochs": 2},
    }

    checkpoint_path = tmp_path / "checkpoint.pth"

    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        global_step=1,
        best_validation_nmse=0.25,
        config=config,
        metadata={
            "model": "test_model",
            "stage": "continuous_unbounded",
            "seed": 1,
        },
    )

    with torch.no_grad():
        model.weight.add_(10.0)

    loaded = load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        expected_config=config,
    )

    assert torch.equal(
        model.weight,
        expected_weight,
    )
    assert scheduler.last_epoch == expected_scheduler_epoch
    assert loaded["epoch"] == 1
    assert loaded["global_step"] == 1
    assert loaded["best_validation_nmse"] == pytest.approx(0.25)


def test_checkpoint_rejects_wrong_configuration(tmp_path):
    model = nn.Linear(4, 2)

    optimizer = build_optimizer(
        model,
        {
            "name": "adam",
            "learning_rate_peak": 1e-3,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.0,
        },
    )

    checkpoint_path = tmp_path / "checkpoint.pth"

    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=0,
        global_step=0,
        best_validation_nmse=float("inf"),
        config={"experiment": {"id": "correct"}},
        metadata={"seed": 1},
    )

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        load_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            expected_config={
                "experiment": {"id": "wrong"}
            },
        )

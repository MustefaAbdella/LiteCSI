"""Tests for the LiteCSI NMSE contract."""

import torch

from datasets import ChannelStandardizer
from evaluation.metrics import (
    linear_to_db,
    mean_nmse,
    per_sample_nmse,
)


def _standardizer():
    return ChannelStandardizer(
        mean=[0.48, 0.52],
        std=[0.02, 0.04],
    )


def _standardize(source, standardizer):
    mean = standardizer.mean
    std = standardizer.std
    return (source - mean) / std


def test_perfect_reconstruction_has_zero_nmse():
    standardizer = _standardizer()

    target_source = torch.full(
        (2, 2, 4, 4),
        0.6,
        dtype=torch.float32,
    )

    target = _standardize(
        target_source,
        standardizer,
    )

    values = per_sample_nmse(
        prediction=target,
        target=target,
        standardizer=standardizer,
    )

    assert torch.equal(
        values,
        torch.zeros_like(values),
    )


def test_offset_removal_and_inverse_standardization():
    standardizer = _standardizer()

    # Target centered CSI is 0.1 everywhere.
    target_source = torch.full(
        (2, 2, 4, 4),
        0.6,
        dtype=torch.float32,
    )

    # Prediction centered CSI is zero everywhere.
    prediction_source = torch.full(
        (2, 2, 4, 4),
        0.5,
        dtype=torch.float32,
    )

    target = _standardize(
        target_source,
        standardizer,
    )

    prediction = _standardize(
        prediction_source,
        standardizer,
    )

    values = per_sample_nmse(
        prediction=prediction,
        target=target,
        standardizer=standardizer,
    )

    # Error energy equals target energy, so NMSE = 1.
    assert torch.allclose(
        values,
        torch.ones_like(values),
        atol=1e-6,
        rtol=0.0,
    )


def test_linear_aggregation_precedes_db_conversion():
    values = torch.tensor(
        [0.01, 1.0],
        dtype=torch.float64,
    )

    linear_mean = mean_nmse(values)
    result_db = linear_to_db(linear_mean)

    expected_linear = torch.tensor(
        0.505,
        dtype=torch.float64,
    )

    expected_db = 10.0 * torch.log10(
        expected_linear
    )

    assert torch.allclose(
        linear_mean,
        expected_linear,
        atol=1e-12,
        rtol=0.0,
    )

    assert torch.allclose(
        result_db,
        expected_db,
        atol=1e-12,
        rtol=0.0,
    )

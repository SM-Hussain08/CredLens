"""Input validation for a single user-supplied observation."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.validation import (
    describe_observation, to_model_frame, validate_observation,
)


def test_accepts_a_well_formed_observation(valid_values):
    assert validate_observation(valid_values).ok


def test_requires_every_feature(valid_values):
    incomplete = dict(valid_values)
    incomplete.pop("PAY_AMT6")
    result = validate_observation(incomplete)
    assert not result.ok
    assert any("PAY_AMT6" in message for message in result.errors)


def test_rejects_unexpected_features(valid_values):
    result = validate_observation(dict(valid_values, AGE=35.0))
    assert not result.ok
    assert any("AGE" in message for message in result.errors)


def test_rejects_non_finite_values(valid_values):
    for bad in (np.nan, np.inf, -np.inf):
        result = validate_observation(dict(valid_values, BILL_AMT1=bad))
        assert not result.ok


def test_rejects_non_numeric_values(valid_values):
    result = validate_observation(dict(valid_values, LIMIT_BAL="a lot"))
    assert not result.ok


@pytest.mark.parametrize("code", [-3, 10, 42, 1.5])
def test_rejects_invalid_repayment_codes(valid_values, code):
    result = validate_observation(dict(valid_values, PAY_0=code))
    assert not result.ok


@pytest.mark.parametrize("code", config.VALID_REPAYMENT_CODES)
def test_accepts_every_observed_repayment_code(valid_values, code):
    assert validate_observation(dict(valid_values, PAY_0=float(code))).ok


def test_accepts_legitimate_negative_bill_amounts(valid_values):
    result = validate_observation(dict(valid_values, BILL_AMT1=-12000.0))
    assert result.ok, "a credit balance is valid, not an error"


def test_rejects_negative_payment_amounts(valid_values):
    assert not validate_observation(dict(valid_values, PAY_AMT1=-500.0)).ok


def test_rejects_a_non_positive_credit_limit(valid_values):
    assert not validate_observation(dict(valid_values, LIMIT_BAL=0.0)).ok


def test_warns_without_blocking_for_out_of_range_values(valid_values):
    result = validate_observation(dict(valid_values, LIMIT_BAL=4_000_000.0))
    assert result.ok
    assert result.warnings


def test_does_not_modify_the_input(valid_values):
    snapshot = dict(valid_values)
    validate_observation(valid_values)
    assert valid_values == snapshot, "validation must never change the input"


def test_model_frame_has_the_canonical_column_order(valid_values):
    frame = to_model_frame(valid_values)
    assert list(frame.columns) == list(config.FEATURES)
    assert frame.shape == (1, 19)


def test_description_covers_six_months(valid_values):
    table = describe_observation(valid_values)
    assert len(table) == 6
    assert list(table["Month (2005)"]) == list(config.MONTH_LABELS)

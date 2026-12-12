"""Validation of a single user-supplied observation.

The app must never silently change what the user typed. Anything genuinely
unusable is an error; anything merely unusual is a warning that is shown next to
the prediction, because an out-of-distribution profile makes both the prediction
and its explanation less trustworthy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config

# Ranges taken from the training partition, used only to flag unusual inputs.
LIMIT_BAL_MIN = 0.0
LIMIT_BAL_MAX_TYPICAL = 1_000_000.0      # NT$; training maximum is 1,000,000
AMOUNT_ABS_MAX_TYPICAL = 2_000_000.0     # NT$; beyond this we warn


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": list(self.errors),
                "warnings": list(self.warnings)}


def validate_observation(values: dict | pd.Series,
                         features: list[str] | None = None) -> ValidationResult:
    """Check completeness, feature names, finiteness, codes and plausible ranges."""
    features = list(features or config.FEATURES)
    result = ValidationResult()

    if isinstance(values, pd.Series):
        values = values.to_dict()
    if not isinstance(values, dict):
        result.errors.append("Observation must be a mapping of feature name to value.")
        return result

    missing = [name for name in features if name not in values]
    if missing:
        result.errors.append(f"Missing required features: {', '.join(missing)}")
    unexpected = [name for name in values if name not in features]
    if unexpected:
        result.errors.append(f"Unexpected features supplied: {', '.join(unexpected)}")
    if result.errors:
        return result

    for name in features:
        raw = values[name]
        try:
            number = float(raw)
        except (TypeError, ValueError):
            result.errors.append(f"{name}: '{raw}' is not a number.")
            continue
        if not math.isfinite(number):
            result.errors.append(f"{name}: value must be finite (received {raw}).")
            continue

        if name in config.REPAYMENT_FEATURES:
            if number != int(number):
                result.errors.append(
                    f"{name}: repayment status must be a whole-number code."
                )
            elif int(number) not in config.VALID_REPAYMENT_CODES:
                result.errors.append(
                    f"{name}: {int(number)} is not a repayment code observed in the "
                    f"dataset (valid: {config.VALID_REPAYMENT_CODES[0]} to "
                    f"{config.VALID_REPAYMENT_CODES[-1]})."
                )
        elif name == "LIMIT_BAL":
            if number <= LIMIT_BAL_MIN:
                result.errors.append("LIMIT_BAL: credit limit must be greater than 0.")
            elif number > LIMIT_BAL_MAX_TYPICAL:
                result.warnings.append(
                    f"LIMIT_BAL: NT$ {number:,.0f} is above the highest credit limit "
                    f"in the training data (NT$ {LIMIT_BAL_MAX_TYPICAL:,.0f}); the "
                    "prediction is an extrapolation."
                )
        elif name in config.PAYMENT_FEATURES:
            if number < 0:
                result.errors.append(
                    f"{name}: a payment amount cannot be negative."
                )
            elif number > AMOUNT_ABS_MAX_TYPICAL:
                result.warnings.append(
                    f"{name}: NT$ {number:,.0f} is far outside the training range."
                )
        elif name in config.BILL_FEATURES:
            # Negative bills are legitimate: a credit balance or an overpayment.
            if abs(number) > AMOUNT_ABS_MAX_TYPICAL:
                result.warnings.append(
                    f"{name}: NT$ {number:,.0f} is far outside the training range."
                )

    if result.ok:
        result.warnings.extend(_consistency_warnings(values))
    return result


def _consistency_warnings(values: dict) -> list[str]:
    """Soft checks for combinations that are possible but worth flagging."""
    notes = []
    limit = float(values["LIMIT_BAL"])
    latest_bill = float(values["BILL_AMT1"])
    if latest_bill > 1.5 * limit:
        notes.append(
            f"The September bill (NT$ {latest_bill:,.0f}) is more than 1.5x the credit "
            f"limit (NT$ {limit:,.0f}). This is rare in the training data."
        )
    bills = [float(values[c]) for c in config.BILL_FEATURES]
    payments = [float(values[c]) for c in config.PAYMENT_FEATURES]
    if all(bill == 0 for bill in bills) and all(p == 0 for p in payments):
        notes.append(
            "Every bill and payment amount is zero, so the model has almost no "
            "financial history to work from."
        )
    if max(float(values[c]) for c in config.REPAYMENT_FEATURES) >= 7:
        notes.append(
            "A repayment status of 7 or more is very uncommon; explanations for "
            "such profiles are based on few similar training examples."
        )
    return notes


def to_model_frame(values: dict, features: list[str] | None = None) -> pd.DataFrame:
    """Build the 1-row DataFrame the model expects, in the canonical order."""
    features = list(features or config.FEATURES)
    row = {name: float(values[name]) for name in features}
    return pd.DataFrame([row], columns=features)


def describe_observation(values: dict) -> pd.DataFrame:
    """Readable six-month table of the profile, for display in the app."""
    rows = []
    for index, month in enumerate(config.MONTH_LABELS):
        rows.append({
            "Month (2005)": month,
            "Repayment status": int(values[config.REPAYMENT_FEATURES[index]]),
            "Bill amount (NT$)": float(values[config.BILL_FEATURES[index]]),
            "Payment amount (NT$)": float(values[config.PAYMENT_FEATURES[index]]),
        })
    return pd.DataFrame(rows)


def observed_ranges(X_train: pd.DataFrame) -> dict:
    """Training-partition ranges, saved to metadata and reused by the app."""
    summary = {}
    for column in X_train.columns:
        series = X_train[column].astype(float)
        summary[column] = {
            "min": float(series.min()), "max": float(series.max()),
            "mean": float(series.mean()), "median": float(series.median()),
            "p01": float(np.percentile(series, 1)),
            "p99": float(np.percentile(series, 99)),
        }
    return summary

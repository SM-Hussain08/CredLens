"""A schema-identical synthetic dataset, used only by the tests.

It has the same columns, dtypes, code ranges and rough shape as the UCI file, so
the pipeline can be exercised without the real data. It is deliberately NOT
importable from src/ or scripts/, so it can never be mistaken for real data in a
pipeline run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def make_frame(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Build a frame with the raw UCI columns: ID + 23 predictors + target."""
    rng = np.random.default_rng(seed)

    limit = rng.choice([20000, 50000, 80000, 120000, 200000, 300000, 500000],
                       size=n, p=[.14, .2, .18, .18, .15, .1, .05]).astype(float)
    codes = np.array([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    weights = np.array([.14, .18, .48, .11, .06, .015, .005, .003, .002, .003, .002])
    weights = weights / weights.sum()
    repayment = rng.choice(codes, size=(n, 6), p=weights).astype(float)
    # Later months correlate with earlier ones, as a real account would.
    for column in range(1, 6):
        carry = rng.random(n) < 0.55
        repayment[carry, column] = repayment[carry, column - 1]

    base_bill = rng.gamma(2.0, limit / 6.0)
    bills = np.zeros((n, 6))
    bills[:, 0] = base_bill
    for column in range(1, 6):
        bills[:, column] = np.maximum(
            bills[:, column - 1] * rng.normal(0.95, 0.12, n), -5000.0)
    negative = rng.random(n) < 0.02
    bills[negative, 0] = -rng.gamma(1.2, 3000.0, negative.sum())

    payments = np.zeros((n, 6))
    for column in range(6):
        ratio = np.where(repayment[:, column] <= -1, 1.0,
                         np.where(repayment[:, column] == 0,
                                  rng.uniform(0.03, 0.25, n),
                                  rng.uniform(0.0, 0.05, n)))
        payments[:, column] = np.maximum(bills[:, column] * ratio, 0.0)
    payments[rng.random(n) < 0.15, 0] = 0.0

    utilisation = np.clip(bills[:, 0] / np.maximum(limit, 1.0), -1, 3)
    score = (-1.7 + 0.62 * repayment[:, 0] + 0.22 * repayment[:, 1]
             + 0.55 * utilisation - 0.0000035 * payments[:, 0]
             - 0.0000012 * limit + rng.normal(0, 0.55, n))
    probability = 1.0 / (1.0 + np.exp(-score))
    target = (rng.random(n) < probability).astype(int)

    frame = pd.DataFrame({
        config.ID_COLUMN: np.arange(1, n + 1),
        "LIMIT_BAL": limit,
        "SEX": rng.integers(1, 3, n),
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "AGE": rng.integers(21, 70, n),
    })
    for position, column in enumerate(config.REPAYMENT_FEATURES):
        frame[column] = repayment[:, position]
    for position, column in enumerate(config.BILL_FEATURES):
        frame[column] = np.round(bills[:, position], 0)
    for position, column in enumerate(config.PAYMENT_FEATURES):
        frame[column] = np.round(payments[:, position], 0)
    frame[config.TARGET] = target
    return frame


def write_csv(path, n: int = 3000, seed: int = 0):
    frame = make_frame(n, seed)
    frame.to_csv(path, index=False)
    return path

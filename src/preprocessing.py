"""Cleaning decisions, the train/test split and the model-specific transforms.

Two rules drive this module:

1. Nothing is fitted before the split, and nothing is fitted on test data.
   Scaling for Logistic Regression lives inside a Pipeline so that it is refitted
   inside every cross-validation fold.
2. One input column per original feature is preserved for the tree models, so
   that LIME and SHAP contributions map straight back to the 19 named features
   the user types into the app.
"""

from __future__ import annotations

import json
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config


# --------------------------------------------------------------- cleaning
def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the (deliberately minimal) cleaning decisions and report them.

    Decisions, all of which are defended in the report:
      * Negative BILL_AMT values are kept. They are credit balances or
        overpayments, not errors.
      * Undocumented repayment codes (-2 and 0) are kept as they are. We do not
        invent meanings for them or collapse them into other codes.
      * Rows are not dropped for duplicate predictor profiles: two different
        customers can legitimately have identical financial records.
      * No imputation is needed because the provider's file has no missing cells
        (this is verified, not assumed).
    """
    log: dict = {"rows_in": int(len(frame))}
    cleaned = frame.copy()

    # Only genuinely unusable rows are removed: a missing target or a missing
    # predictor cannot be used for supervised learning.
    required = config.FEATURES + [config.TARGET]
    bad = cleaned[required].isna().any(axis=1)
    log["rows_dropped_missing_required"] = int(bad.sum())
    cleaned = cleaned.loc[~bad].copy()

    cleaned[config.TARGET] = cleaned[config.TARGET].astype(int)
    for col in config.REPAYMENT_FEATURES:
        cleaned[col] = cleaned[col].astype(int)
    for col in config.BILL_FEATURES + config.PAYMENT_FEATURES + ["LIMIT_BAL"]:
        cleaned[col] = cleaned[col].astype(float)

    unexpected_codes: dict[str, list[int]] = {}
    for col in config.REPAYMENT_FEATURES:
        extra = sorted(set(cleaned[col].unique()) - set(config.VALID_REPAYMENT_CODES))
        if extra:
            unexpected_codes[col] = [int(v) for v in extra]
    log["unexpected_repayment_codes"] = unexpected_codes
    log["negative_bill_rows_kept"] = int(
        (cleaned[config.BILL_FEATURES] < 0).any(axis=1).sum()
    )
    log["duplicate_predictor_profiles_kept"] = int(
        cleaned.duplicated(subset=config.FEATURES).sum()
    )
    log["rows_out"] = int(len(cleaned))
    return cleaned, log


def build_feature_matrix(
    frame: pd.DataFrame, features: Iterable[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned frame into X (named columns, fixed order) and y.

    ID is excluded from X. The index is preserved so that evaluation results can
    be joined back to the original rows by index rather than by position.
    """
    features = list(features) if features is not None else list(config.FEATURES)
    X = frame[features].copy()
    y = frame[config.TARGET].copy()
    return X, y


# --------------------------------------------------------------- splitting
def make_split(X: pd.DataFrame, y: pd.Series, test_size: float | None = None,
               seed: int | None = None):
    """Stratified hold-out split. Created before anything is fitted."""
    test_size = config.TEST_SIZE if test_size is None else test_size
    seed = config.RANDOM_SEED if seed is None else seed
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def make_cv(folds: int | None = None, seed: int | None = None) -> StratifiedKFold:
    folds = config.CV_FOLDS if folds is None else folds
    seed = config.RANDOM_SEED if seed is None else seed
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)


def save_split_indices(X_train, X_test, dataset_checksum: str | None = None,
                       path=None) -> None:
    """Write the exact row indices of each partition so the split is reproducible."""
    path = config.SPLIT_INDEX_PATH if path is None else path
    payload = {
        "random_seed": config.RANDOM_SEED,
        "test_size": config.TEST_SIZE,
        "dataset_sha256": dataset_checksum,
        "feature_order": list(config.FEATURES),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_index": [int(i) for i in X_train.index],
        "test_index": [int(i) for i in X_test.index],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def check_no_leakage(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """Confirm the two partitions share no rows (by index or by content)."""
    shared_index = set(X_train.index) & set(X_test.index)
    train_keys = set(map(tuple, X_train.to_numpy().tolist()))
    test_keys = set(map(tuple, X_test.to_numpy().tolist()))
    return {
        "shared_index_count": len(shared_index),
        "identical_profile_overlap": len(train_keys & test_keys),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }


# --------------------------------------------------------------- transforms
def make_scaling_preprocessor(features: Iterable[str] | None = None) -> ColumnTransformer:
    """StandardScaler for the monetary columns; repayment codes passed through.

    Used only by the interpretable Logistic Regression baseline. The tree models
    need no scaling, which is also what keeps their explanations on the original
    feature scale.
    """
    features = list(features) if features is not None else list(config.FEATURES)
    monetary = [f for f in features if f not in config.REPAYMENT_FEATURES]
    codes = [f for f in features if f in config.REPAYMENT_FEATURES]
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), monetary),
            ("passthrough", "passthrough", codes),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_logistic_pipeline(estimator, features: Iterable[str] | None = None) -> Pipeline:
    """Scaler + linear model, so the scaler is refitted inside each CV fold."""
    return Pipeline([("prep", make_scaling_preprocessor(features)), ("model", estimator)])


def class_balance(y: pd.Series | np.ndarray) -> dict:
    values, counts = np.unique(np.asarray(y), return_counts=True)
    total = int(counts.sum())
    return {
        "counts": {int(v): int(c) for v, c in zip(values, counts)},
        "proportions": {int(v): float(c / total) for v, c in zip(values, counts)},
        "total": total,
    }

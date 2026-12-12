"""Feature handling, the split, and leakage control."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocessing import (
    build_feature_matrix, check_no_leakage, class_balance, clean_frame,
    make_cv, make_logistic_pipeline, make_split,
)


def test_feature_count_and_order(split):
    X_train = split["X_train"]
    assert X_train.shape[1] == 19
    assert list(X_train.columns) == list(config.FEATURES)
    assert len(config.FEATURES) > 15, "the brief requires more than 15 predictors"


def test_target_and_id_are_excluded(split):
    columns = set(split["X_train"].columns)
    assert config.TARGET not in columns
    assert config.ID_COLUMN not in columns
    for demographic in config.DEMOGRAPHIC_COLUMNS:
        assert demographic not in columns


def test_september_column_is_pay_0():
    assert config.REPAYMENT_FEATURES[0] == "PAY_0"
    assert "PAY_1" not in config.FEATURES


def test_splits_are_disjoint_and_stratified(split):
    report = check_no_leakage(split["X_train"], split["X_test"])
    assert report["shared_index_count"] == 0
    train_rate = split["y_train"].mean()
    test_rate = split["y_test"].mean()
    assert abs(train_rate - test_rate) < 0.02, "stratification should hold the rate"


def test_split_is_reproducible(raw_frame):
    cleaned, _ = clean_frame(raw_frame)
    X, y = build_feature_matrix(cleaned)
    first = make_split(X, y)
    second = make_split(X, y)
    assert list(first[0].index) == list(second[0].index)
    assert list(first[1].index) == list(second[1].index)


def test_dtypes_are_numeric_and_finite(split):
    for frame in (split["X_train"], split["X_test"]):
        assert all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns)
        assert np.isfinite(frame.to_numpy(dtype=float)).all()


def test_cleaning_keeps_negative_bills_and_undocumented_codes(raw_frame):
    frame = raw_frame.copy()
    frame.loc[frame.index[0], "BILL_AMT1"] = -4321.0
    frame.loc[frame.index[1], "PAY_0"] = -2
    cleaned, log = clean_frame(frame)
    assert (cleaned["BILL_AMT1"] < 0).any()
    assert -2 in set(cleaned["PAY_0"].unique())
    assert log["unexpected_repayment_codes"] == {}
    assert log["rows_out"] <= log["rows_in"]


def test_cleaning_drops_only_unusable_rows(raw_frame):
    frame = raw_frame.copy()
    frame.loc[frame.index[5], "LIMIT_BAL"] = np.nan
    cleaned, log = clean_frame(frame)
    assert log["rows_dropped_missing_required"] == 1
    assert len(cleaned) == len(frame) - 1


def test_scaler_lives_inside_the_pipeline():
    from sklearn.linear_model import LogisticRegression

    pipeline = make_logistic_pipeline(LogisticRegression(max_iter=100))
    assert list(dict(pipeline.steps)) == ["prep", "model"]


def test_scaling_is_fitted_on_training_data_only(split):
    """A refit inside CV must not see held-out rows."""
    from sklearn.linear_model import LogisticRegression

    pipeline = make_logistic_pipeline(LogisticRegression(max_iter=200))
    pipeline.fit(split["X_train"], split["y_train"])
    scaler = pipeline.named_steps["prep"].named_transformers_["scale"]
    monetary = [f for f in config.FEATURES if f not in config.REPAYMENT_FEATURES]
    expected = split["X_train"][monetary].mean().to_numpy()
    assert np.allclose(scaler.mean_, expected)


def test_cv_is_stratified_and_seeded():
    cv = make_cv()
    assert cv.get_n_splits() == config.CV_FOLDS
    assert cv.shuffle is True
    assert cv.random_state == config.RANDOM_SEED


def test_class_balance_sums_to_total(split):
    balance = class_balance(split["y_train"])
    assert sum(balance["counts"].values()) == balance["total"]
    assert pytest.approx(sum(balance["proportions"].values()), abs=1e-9) == 1.0

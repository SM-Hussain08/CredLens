"""Test-set metric computation."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import config
from src.evaluation import (
    comparison_table, curve_data, evaluate_model, positive_class_index,
    predict_default_probability,
)


def test_metrics_cover_what_the_brief_asks_for(model, split):
    metrics = evaluate_model(model, split["X_test"], split["y_test"])
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                "average_precision", "brier_score", "confusion_matrix"):
        assert key in metrics
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["n_test"] == len(split["y_test"])


def test_confusion_matrix_sums_to_the_test_size(model, split):
    metrics = evaluate_model(model, split["X_test"], split["y_test"])
    matrix = metrics["confusion_matrix"]
    assert sum(matrix.values()) == len(split["y_test"])


def test_auc_matches_a_direct_computation(model, split):
    probabilities = predict_default_probability(model, split["X_test"])
    metrics = evaluate_model(model, split["X_test"], split["y_test"])
    assert metrics["roc_auc"] == pytest.approx(
        roc_auc_score(split["y_test"], probabilities))


def test_threshold_is_applied_as_stated(model, split):
    probabilities = predict_default_probability(model, split["X_test"])
    metrics = evaluate_model(model, split["X_test"], split["y_test"],
                             threshold=0.3)
    predicted = (probabilities >= 0.3).sum()
    matrix = metrics["confusion_matrix"]
    assert matrix["false_positive"] + matrix["true_positive"] == predicted


def test_positive_class_index_is_used_for_probabilities(model, split):
    index = positive_class_index(model)
    direct = np.asarray(model.predict_proba(split["X_test"]))[:, index]
    assert np.allclose(direct, predict_default_probability(model, split["X_test"]))


def test_curves_are_monotone_in_the_right_direction(model, split):
    curves = curve_data(model, split["X_test"], split["y_test"])
    fpr, tpr, auc = curves["roc"]
    assert fpr[0] == 0.0 and fpr[-1] == 1.0
    assert np.all(np.diff(fpr) >= 0)
    assert 0.0 <= auc <= 1.0

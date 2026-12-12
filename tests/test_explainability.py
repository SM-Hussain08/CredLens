"""LIME/SHAP wrapper logic: class mapping, diagnostics, additivity, agreement."""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.explainability import (
    directional_agreement, make_predict_fn, positive_class_index,
    rank_by_absolute_importance, top_k_agreement, _shap_values_and_base,
)


# ----------------------------------------------------------- class-1 mapping
def test_positive_class_index_is_located_not_assumed(model):
    index = positive_class_index(model)
    assert list(model.classes_)[index] == config.POSITIVE_CLASS


def test_predict_fn_returns_both_columns_in_class_order(model, split):
    features = list(split["X_train"].columns)
    predict = make_predict_fn(model, features)
    probabilities = predict(split["X_test"].head(5).to_numpy(dtype=float))
    assert probabilities.shape == (5, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_explanation_targets_class_one_even_when_predicted_class_is_zero(
        explainer, split):
    probabilities = explainer.predict_fn(split["X_test"].to_numpy(dtype=float))
    low = int(np.argmin(probabilities[:, explainer.class_index]))
    result = explainer.explain(split["X_test"].iloc[[low]], num_samples=400)
    assert result["prediction"]["predicted_class"] == 0
    assert result["prediction"]["probability_default"] < 0.5
    assert result["shap"]["base_value"] > 0  # the class-1 baseline, not class 0


# ----------------------------------------------------------- shape handling
@pytest.mark.parametrize("shape", ["single_output", "per_class_3d", "per_class_2d"])
def test_shap_shapes_are_inspected_not_assumed(shape):
    n_features = 19
    contributions = np.arange(n_features) * 0.01

    class Explanation:
        pass

    explanation = Explanation()
    if shape == "single_output":
        explanation.values = contributions[None, :]
        explanation.base_values = np.array([0.22])
    elif shape == "per_class_3d":
        values = np.zeros((1, n_features, 2))
        values[0, :, 1] = contributions
        explanation.values = values
        explanation.base_values = np.array([[0.78, 0.22]])
    else:
        values = np.zeros((n_features, 2))
        values[:, 1] = contributions
        explanation.values = values
        explanation.base_values = np.array([0.78, 0.22])

    values, base = _shap_values_and_base(explanation, n_features, 1)
    assert np.allclose(values, contributions)
    assert base == pytest.approx(0.22)


def test_shap_rejects_a_wrong_feature_count():
    class Explanation:
        values = np.zeros((1, 5))
        base_values = np.array([0.2])

    with pytest.raises(ValueError):
        _shap_values_and_base(Explanation(), 19, 1)


# ----------------------------------------------------------- diagnostics
def test_lime_returns_a_weight_for_every_original_feature(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    assert set(result["lime"]["weights"]) == set(explainer.feature_names)
    assert set(result["shap"]["values"]) == set(explainer.feature_names)


def test_lime_diagnostics_are_finite(explainer, observation):
    lime_part = explainer.explain(observation, num_samples=600)["lime"]
    for key in ("fidelity_r2", "black_box_probability", "surrogate_probability",
                "local_prediction_error"):
        assert np.isfinite(lime_part[key]), key
    assert lime_part["local_prediction_error"] == pytest.approx(
        abs(lime_part["black_box_probability"] - lime_part["surrogate_probability"])
    )


def test_lime_black_box_probability_matches_the_model(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    assert result["lime"]["black_box_probability"] == pytest.approx(
        result["prediction"]["probability_default"], abs=1e-12)


def test_shap_reconstruction_is_additive(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    shap_part = result["shap"]
    total = shap_part["base_value"] + sum(shap_part["values"].values())
    assert shap_part["reconstructed_probability"] == pytest.approx(total, abs=1e-12)
    assert shap_part["absolute_reconstruction_error"] < 1e-6


def test_probabilities_are_valid(explainer, observation):
    prediction = explainer.explain(observation, num_samples=400)["prediction"]
    assert 0.0 <= prediction["probability_default"] <= 1.0
    total = (prediction["probability_default"]
             + prediction["probability_no_default"])
    assert total == pytest.approx(1.0)
    assert set(prediction["class_probabilities"]) == set(config.CLASS_NAMES)


def test_scale_is_stated(explainer, observation):
    result = explainer.explain(observation, num_samples=400)
    assert "probability" in result["scale"]
    assert "probability" in result["shap"]["scale"]


def test_explanations_are_reproducible_for_a_fixed_seed(explainer, observation):
    first = explainer.explain(observation, num_samples=500, lime_seed=11)
    second = explainer.explain(observation, num_samples=500, lime_seed=11)
    assert first["lime"]["weights"] == second["lime"]["weights"]
    assert first["lime"]["fidelity_r2"] == pytest.approx(
        second["lime"]["fidelity_r2"])


# ----------------------------------------------------------- agreement
def test_ranking_is_deterministic_under_ties():
    contributions = {"b": 0.5, "a": -0.5, "c": 0.1}
    assert rank_by_absolute_importance(contributions, 2) == ["a", "b"]


@pytest.mark.parametrize("shap_top,expected", [
    (["f1", "f2", "f3"], 1.0),
    (["f1", "f2", "f9"], 2 / 3),
    (["f1", "f8", "f9"], 1 / 3),
    (["f7", "f8", "f9"], 0.0),
])
def test_top_k_agreement_edge_cases(shap_top, expected):
    lime = {f"f{i}": 1.0 / i for i in range(1, 10)}
    shap = {name: 0.0 for name in lime}
    for rank, name in enumerate(shap_top):
        shap[name] = 10.0 - rank
    result = top_k_agreement(lime, shap, 3)
    assert result["agreement"] == pytest.approx(expected)
    assert len(result["lime_top"]) == 3 and len(result["shap_top"]) == 3


def test_directional_agreement_counts_only_comparable_features():
    lime = {"a": 0.5, "b": -0.3, "c": 0.0}
    shap = {"a": 0.2, "b": 0.4, "c": 0.9}
    result = directional_agreement(lime, shap, ["a", "b", "c"])
    assert result["denominator"] == 2
    assert result["matching"] == 1
    assert result["agreement"] == pytest.approx(0.5)
    assert result["per_feature"]["c"].startswith("not comparable")


def test_directional_agreement_is_na_when_nothing_is_comparable():
    result = directional_agreement({"a": 0.0}, {"a": 0.0}, ["a"])
    assert result["agreement"] is None, "must be N/A, never 0"
    assert result["denominator"] == 0


def test_agreement_is_computed_over_original_feature_names(explainer, observation):
    agreement = explainer.explain(observation, num_samples=400)["agreement"]
    assert set(agreement["lime_top"]) <= set(config.FEATURES)
    assert set(agreement["shap_top"]) <= set(config.FEATURES)
    assert agreement["agreement"] in {0.0, 1 / 3, 2 / 3, 1.0}


# ----------------------------------------------------------- the real libraries
def test_real_lime_and_shap_if_installed(model, split):
    """Runs only where lime and shap are installed; verified on the real stack."""
    pytest.importorskip("lime")
    pytest.importorskip("shap")
    from src.explainability import CredLensExplainer

    X_train = split["X_train"].head(400)
    built = CredLensExplainer.build(
        model, X_train, background=X_train.head(40), verbose=False)
    result = built.explain(split["X_test"].iloc[[0]], num_samples=500)
    assert np.isfinite(result["lime"]["fidelity_r2"])
    assert len(result["lime"]["weights"]) == len(config.FEATURES)
    assert result["shap"]["absolute_reconstruction_error"] < 1e-3
    assert result["agreement"]["agreement"] in {0.0, 1 / 3, 2 / 3, 1.0}

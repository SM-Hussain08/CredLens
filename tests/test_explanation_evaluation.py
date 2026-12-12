"""The reliability study: sampling, summaries, case selection, seed stability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.explanation_evaluation import (
    METRIC_COLUMNS, evaluate_explanations, select_evaluation_sample,
    select_representative_cases, seed_stability, summarise, summarise_subsets,
)
from tests.doubles import FakeLimeTabularExplainer


@pytest.fixture(scope="module")
def study(explainer, split):
    sample = select_evaluation_sample(split["X_test"], n=12)
    labels = split["y_test"].loc[sample.index]
    return evaluate_explanations(explainer, sample, labels, num_samples=300,
                                 verbose=False)


def test_sampling_is_reproducible_and_nested(split):
    first = select_evaluation_sample(split["X_test"], n=20)
    second = select_evaluation_sample(split["X_test"], n=20)
    assert list(first.index) == list(second.index)
    assert set(first.index) <= set(split["X_test"].index)
    assert list(first.head(10).index) == list(first.index[:10])


def test_every_required_field_is_recorded(study):
    frame, details = study
    required = {
        "row_index", "actual_class", "predicted_class", "default_probability",
        "lime_fidelity_r2", "lime_surrogate_probability",
        "lime_local_prediction_error", "shap_base_value",
        "shap_reconstructed_probability", "shap_absolute_reconstruction_error",
        "lime_top1", "shap_top1", "shared_features", "top3_agreement",
        "directional_agreement", "directional_denominator",
    }
    assert required <= set(frame.columns)
    assert len(details) == len(frame)


def test_results_are_joined_by_index_not_position(study, split):
    frame, _ = study
    for row in frame.itertuples():
        assert row.actual_class == int(split["y_test"].loc[row.row_index])


def test_diagnostics_are_in_range(study):
    frame, _ = study
    assert frame["default_probability"].between(0, 1).all()
    assert (frame["shap_absolute_reconstruction_error"] < 1e-6).all()
    assert frame["top3_agreement"].isin([0.0, 1 / 3, 2 / 3, 1.0]).all()
    assert np.isfinite(frame["lime_fidelity_r2"]).all()
    assert frame["n_shared"].between(0, 3).all()


def test_summary_has_the_five_required_statistics(study):
    frame, _ = study
    summary = summarise(frame)
    for column in METRIC_COLUMNS:
        stats = summary[column]
        assert set(stats) >= {"mean", "median", "std", "min", "max",
                              "n_applicable"}
    assert summary["n_observations"] == len(frame)


def test_na_directional_values_are_excluded_from_the_summary():
    frame = pd.DataFrame({
        "lime_fidelity_r2": [0.8, 0.6],
        "lime_local_prediction_error": [0.01, 0.02],
        "shap_absolute_reconstruction_error": [1e-9, 1e-9],
        "top3_agreement": [1.0, 0.0],
        "directional_agreement": [1.0, None],
        "n_shared": [3, 0],
        "predicted_class": [1, 0],
        "actual_class": [1, 0],
    })
    summary = summarise(frame)
    assert summary["directional_agreement"]["n_applicable"] == 1
    assert summary["directional_agreement"]["mean"] == pytest.approx(1.0)
    assert summary["directional_not_applicable"] == 1


def test_both_the_subset_and_the_full_sample_are_summarised(study):
    frame, _ = study
    summary = summarise_subsets(frame, subset_size=5)
    assert "first_5" in summary and f"all_{len(frame)}" in summary
    assert summary["first_5"]["n_observations"] == 5
    assert "note" in summary


def test_three_representative_cases_are_selected(study):
    frame, details = study
    cases = select_representative_cases(frame, details)
    assert set(cases) == {"high_fidelity_strong_agreement", "low_fidelity",
                          "substantial_disagreement"}
    for case in cases.values():
        assert case["row_index"] in set(frame["row_index"])
        assert isinstance(case["criterion_met_exactly"], bool)
        if not case["criterion_met_exactly"]:
            assert case["fallback_note"], "an unmet criterion must be declared"
        assert len(case["lime_top3"]) == 3 and len(case["shap_top3"]) == 3


def test_low_fidelity_case_is_the_lowest_observed(study):
    frame, details = study
    cases = select_representative_cases(frame, details)
    chosen = cases["low_fidelity"]["row_index"]
    worst = frame.loc[frame["lime_fidelity_r2"].idxmin(), "row_index"]
    assert chosen == worst


def test_seed_stability_changes_only_the_seed(explainer, split):
    features = list(split["X_train"].columns)
    training = split["X_train"].to_numpy(dtype=float)

    def build(seed):
        return FakeLimeTabularExplainer(
            training, features,
            categorical_features=[features.index(c)
                                  for c in config.REPAYMENT_FEATURES],
            random_state=seed)

    seeds = [1, 2, 3, 4, 5]
    frame, summary = seed_stability(build, explainer, split["X_test"].iloc[[0]],
                                   seeds=seeds, num_samples=300, verbose=False)
    assert list(frame["seed"]) == seeds
    assert summary["n_pairs"] == 10          # C(5, 2)
    assert 0.0 <= summary["mean_pairwise_overlap"] <= 1.0
    assert frame["black_box_probability"].nunique() == 1, \
        "the model prediction must not change with the LIME seed"
    assert set(frame.columns) >= {"top1", "top2", "top3"}
    assert all(0 < count <= len(seeds)
               for count in summary["appearance_counts"].values())


def test_seed_stability_restores_the_original_explainer(explainer, split):
    features = list(split["X_train"].columns)
    before = explainer.lime_explainer

    def build(seed):
        return FakeLimeTabularExplainer(
            split["X_train"].to_numpy(dtype=float), features, random_state=seed)

    seed_stability(build, explainer, split["X_test"].iloc[[0]], seeds=[1, 2],
                   num_samples=200, verbose=False)
    assert explainer.lime_explainer is before

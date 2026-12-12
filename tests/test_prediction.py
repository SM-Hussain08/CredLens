"""Artifact round-trip: save, reload in a fresh process, explain."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from src import config
from src.evaluation import evaluate_model, predict_default_probability
from src.prediction import (
    ModelCore, build_metadata, explain_single, load_bundle, load_core,
    package_versions, predict_core, save_artifacts,
)


@pytest.fixture(scope="module")
def saved(tmp_path_factory, model, split, explainer, monkeypatch_module=None):
    """Save the artifacts into a temporary artifacts directory."""
    directory = tmp_path_factory.mktemp("artifacts")
    original = config.ARTIFACTS_DIR
    paths = {
        "ARTIFACTS_DIR": config.ARTIFACTS_DIR,
        "MODEL_PATH": config.MODEL_PATH,
        "BASELINE_MODEL_PATH": config.BASELINE_MODEL_PATH,
        "LIME_EXPLAINER_PATH": config.LIME_EXPLAINER_PATH,
        "SHAP_EXPLAINER_PATH": config.SHAP_EXPLAINER_PATH,
        "METADATA_PATH": config.METADATA_PATH,
        "METRICS_PATH": config.METRICS_PATH,
        "LIME_BACKGROUND_PATH": config.LIME_BACKGROUND_PATH,
        "SHAP_BACKGROUND_PATH": config.SHAP_BACKGROUND_PATH,
        "SPLIT_INDEX_PATH": config.SPLIT_INDEX_PATH,
    }
    config.ARTIFACTS_DIR = directory
    for name, path in paths.items():
        if name != "ARTIFACTS_DIR":
            setattr(config, name, directory / path.name)

    X_train = split["X_train"]
    background = X_train.sample(n=40, random_state=config.RANDOM_SEED)
    metrics = {"final_model": "Random Forest",
               "test": {"Random Forest": evaluate_model(
                   model, split["X_test"], split["y_test"])}}
    metadata = build_metadata("Random Forest", model, X_train,
                              explainer.shap_engine, {"max_depth": 8}, "deadbeef")
    written = save_artifacts(model, X_train, background, explainer.shap_engine,
                             explainer.lime_explainer, metadata, metrics)
    yield {"dir": directory, "written": written, "metadata": metadata}

    config.ARTIFACTS_DIR = original
    for name, path in paths.items():
        setattr(config, name, path)


def test_every_required_artifact_is_written(saved):
    expected = {"model", "metadata", "model_metrics", "lime_training_data",
                "shap_background"}
    assert expected <= set(saved["written"])
    for path in saved["written"].values():
        from pathlib import Path

        assert Path(path).exists()


def test_metadata_records_what_inference_needs(saved):
    metadata = saved["metadata"]
    assert metadata["feature_order"] == list(config.FEATURES)
    assert metadata["n_features"] == 19
    assert metadata["positive_class"] == 1
    assert metadata["class_order"] == [0, 1]
    assert metadata["explained_output_scale"] == "probability"
    assert metadata["decision_threshold"] == config.DECISION_THRESHOLD
    assert metadata["random_seed"] == config.RANDOM_SEED
    assert "package_versions" in metadata
    assert metadata["dataset_sha256"] == "deadbeef"


def test_reloaded_model_gives_identical_predictions(saved, model, split):
    core = load_core(saved["dir"])
    assert isinstance(core, ModelCore)
    sample = split["X_test"].head(25)
    expected = predict_default_probability(model, sample)
    actual = predict_default_probability(core.model, sample)
    assert np.max(np.abs(expected - actual)) == 0.0


def test_reloaded_probabilities_are_valid(saved, split):
    core = load_core(saved["dir"])
    probabilities = np.asarray(
        core.model.predict_proba(split["X_test"].head(20)), dtype=float)
    assert probabilities.shape == (20, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_saved_explainer_inputs_round_trip(saved, split):
    core = load_core(saved["dir"])
    assert list(core.lime_training.columns) == list(config.FEATURES)
    assert len(core.lime_training) == len(split["X_train"])
    assert len(core.background) == 40
    assert core.class_index == 1


def test_predict_from_the_saved_model_alone(saved, valid_values):
    core = load_core(saved["dir"])
    prediction = predict_core(core, valid_values)
    assert 0.0 <= prediction["probability_default"] <= 1.0
    assert prediction["predicted_class"] in (0, 1)
    assert prediction["predicted_label"] in config.CLASS_NAMES


def test_prediction_rejects_an_invalid_observation(saved, valid_values):
    core = load_core(saved["dir"])
    with pytest.raises(ValueError):
        predict_core(core, dict(valid_values, PAY_0=99))


def test_full_bundle_loads_where_lime_and_shap_are_installed(saved, valid_values):
    pytest.importorskip("lime")
    pytest.importorskip("shap")
    bundle = load_bundle(saved["dir"])
    assert bundle.explainer is not None
    with pytest.raises(ValueError):
        explain_single(bundle, dict(valid_values, PAY_0=99))
    result = explain_single(bundle, valid_values, num_samples=400)
    assert result["shap"]["absolute_reconstruction_error"] < 1e-3


def test_a_fresh_process_can_import_and_reload(saved):
    """The strongest form of the check: a new interpreter, no warm state."""
    code = (
        "import sys; sys.path.insert(0, '.');"
        "from pathlib import Path;"
        "from src.prediction import load_core;"
        f"b = load_core(Path(r'{saved['dir']}'));"
        "print(b.metadata['model_name'], len(b.feature_names))"
    )
    completed = subprocess.run([sys.executable, "-c", code], cwd=str(config.ROOT),
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "Random Forest 19" in completed.stdout


def test_package_versions_are_recorded():
    versions = package_versions()
    assert versions["python"]
    for name in ("numpy", "pandas", "sklearn", "joblib"):
        assert versions[name] != "not installed"

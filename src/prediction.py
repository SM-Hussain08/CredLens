"""Saving and reloading inference artifacts, and reusable single-row inference.

The deployed app calls load_bundle() and nothing else. It never fits the
predictive model. Fitting LIME's local surrogate at explanation time is part of
how LIME works and is not model retraining.
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.explainability import (
    CredLensExplainer, ShapEngine, build_lime_explainer, build_shap_explainer,
    engine_metadata, make_predict_fn, positive_class_index,
)

TRACKED_PACKAGES = [
    "numpy", "pandas", "scipy", "sklearn", "xgboost", "lime", "shap",
    "joblib", "cloudpickle", "matplotlib", "streamlit",
]


def package_versions() -> dict:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = getattr(importlib.import_module(name), "__version__", "unknown")
        except Exception:
            versions[name] = "not installed"
    return versions


# --------------------------------------------------------------- saving
def save_artifacts(model, X_train: pd.DataFrame, background: pd.DataFrame,
                   shap_engine: ShapEngine, lime_explainer, metadata: dict,
                   metrics: dict, baseline_model=None) -> dict:
    """Write everything the app needs. Returns a map of what was written where."""
    config.ensure_directories()
    written: dict[str, str] = {}

    joblib.dump(model, config.MODEL_PATH)
    written["model"] = str(config.MODEL_PATH)
    if baseline_model is not None:
        joblib.dump(baseline_model, config.BASELINE_MODEL_PATH)
        written["baseline_model"] = str(config.BASELINE_MODEL_PATH)

    # LIME needs the training-data statistics. The pickle is the fast path; the
    # compressed CSV lets a fresh process (or a different package version)
    # rebuild an identical explainer without touching the model.
    X_train.to_csv(config.LIME_BACKGROUND_PATH, index=False, compression="gzip")
    written["lime_training_data"] = str(config.LIME_BACKGROUND_PATH)
    background.to_csv(config.SHAP_BACKGROUND_PATH, index=False)
    written["shap_background"] = str(config.SHAP_BACKGROUND_PATH)

    metadata = dict(metadata)
    for label, obj, path in (
        ("lime_explainer", lime_explainer, config.LIME_EXPLAINER_PATH),
        ("shap_explainer", shap_engine.explainer, config.SHAP_EXPLAINER_PATH),
    ):
        try:
            joblib.dump(obj, path)
            written[label] = str(path)
            metadata[f"{label}_pickled"] = True
        except Exception as error:                 # pragma: no cover - env specific
            print(f"  WARNING: could not pickle {label}: {error}")
            print(f"  It will be rebuilt from saved training data at load time.")
            metadata[f"{label}_pickled"] = False

    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    written["metadata"] = str(config.METADATA_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    written["model_metrics"] = str(config.METRICS_PATH)
    return written


def build_metadata(model_name: str, model, X_train: pd.DataFrame,
                   shap_engine: ShapEngine, best_params: dict,
                   dataset_checksum: str | None, seed: int | None = None,
                   extra: dict | None = None) -> dict:
    from src.validation import observed_ranges

    seed = config.RANDOM_SEED if seed is None else seed
    metadata = {
        "project": "CredLens - Explainable Credit Risk Intelligence",
        "model_name": model_name,
        "model_class": type(model).__name__,
        "feature_order": list(X_train.columns),
        "n_features": int(X_train.shape[1]),
        "target": config.TARGET,
        "class_order": [int(c) for c in getattr(model, "classes_", [0, 1])],
        "positive_class": config.POSITIVE_CLASS,
        "positive_class_index": positive_class_index(model),
        "class_names": list(config.CLASS_NAMES),
        "decision_threshold": config.DECISION_THRESHOLD,
        "explained_output_scale": "probability",
        "random_seed": seed,
        "best_params": best_params,
        "dataset_sha256": dataset_checksum,
        "lime": {
            "num_samples": config.LIME_NUM_SAMPLES,
            "discretize_continuous": True,
            "categorical_features": list(config.REPAYMENT_FEATURES),
            "seeds_for_stability_test": list(config.LIME_SEEDS),
        },
        "shap": engine_metadata(shap_engine),
        "training_rows": int(len(X_train)),
        "training_ranges": observed_ranges(X_train),
        "package_versions": package_versions(),
    }
    if extra:
        metadata.update(extra)
    return metadata


# --------------------------------------------------------------- loading
@dataclass
class ModelCore:
    """The model and its metadata, loaded without touching LIME or SHAP.

    Kept separate so the artifact round-trip can be tested (and a prediction
    served) even in an environment where the explanation libraries are absent.
    """
    model: object
    metadata: dict
    metrics: dict
    lime_training: pd.DataFrame
    background: pd.DataFrame
    directory: Path

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata.get("feature_order", config.FEATURES))

    @property
    def class_index(self) -> int:
        return positive_class_index(self.model)


@dataclass
class InferenceBundle:
    model: object
    explainer: CredLensExplainer
    metadata: dict
    metrics: dict
    notes: list[str]

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata.get("feature_order", config.FEATURES))


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def load_core(artifacts_dir: Path | None = None) -> ModelCore:
    """Load the model, metadata, metrics and the saved explainer inputs."""
    directory = Path(artifacts_dir) if artifacts_dir else config.ARTIFACTS_DIR

    model_path = directory / config.MODEL_PATH.name
    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved model at {model_path}. Run: python -m scripts.train_models"
        )
    model = joblib.load(model_path)
    metadata = _load_json(directory / config.METADATA_PATH.name)
    metrics = _load_json(directory / config.METRICS_PATH.name)
    features = list(metadata.get("feature_order", config.FEATURES))

    lime_training = pd.read_csv(directory / config.LIME_BACKGROUND_PATH.name)
    lime_training = lime_training.loc[:, features].astype(float)
    background = pd.read_csv(directory / config.SHAP_BACKGROUND_PATH.name)
    background = background.loc[:, features].astype(float)

    return ModelCore(model=model, metadata=metadata, metrics=metrics,
                     lime_training=lime_training, background=background,
                     directory=directory)


def load_bundle(artifacts_dir: Path | None = None, verbose: bool = False
                ) -> InferenceBundle:
    """Load the model and both explainers from disk. The model is never refitted."""
    core = load_core(artifacts_dir)
    notes: list[str] = []
    features = core.feature_names
    seed = core.metadata.get("random_seed", config.RANDOM_SEED)

    # --- LIME: load the pickle if it is usable, otherwise rebuild from stats.
    lime_explainer = None
    lime_path = core.directory / config.LIME_EXPLAINER_PATH.name
    if lime_path.exists():
        try:
            lime_explainer = joblib.load(lime_path)
            notes.append("LIME explainer loaded from saved artifact.")
        except Exception as error:
            notes.append(
                f"Saved LIME explainer could not be loaded "
                f"({type(error).__name__}: {error or 'no detail'}); rebuilt from "
                f"saved training statistics.")
    if lime_explainer is None:
        lime_explainer = build_lime_explainer(core.lime_training, seed, features)
        notes.append("LIME explainer rebuilt from saved training statistics.")

    # --- SHAP: the explainer references the model, so prefer rebuilding it
    #     against the loaded model; fall back to the pickle if that fails.
    class_index = core.class_index
    try:
        shap_engine = build_shap_explainer(core.model, core.background, features,
                                           class_index, verbose=verbose)
        notes.append(f"SHAP engine: {shap_engine.name}")
    except Exception as error:                     # pragma: no cover - env specific
        shap_path = core.directory / config.SHAP_EXPLAINER_PATH.name
        if shap_path.exists():
            shap_engine = ShapEngine(
                joblib.load(shap_path),
                core.metadata.get("shap", {}).get("name", "saved SHAP explainer"),
                features, class_index)
            notes.append(f"SHAP engine loaded from saved artifact ({error}).")
        else:
            raise

    explainer = CredLensExplainer(
        model=core.model, feature_names=features, lime_explainer=lime_explainer,
        shap_engine=shap_engine, class_index=class_index,
        predict_fn=make_predict_fn(core.model, features),
    )
    if verbose:
        for note in notes:
            print(f"  {note}")
    return InferenceBundle(core.model, explainer, core.metadata, core.metrics, notes)


# --------------------------------------------------------------- inference
def predict_core(core: ModelCore, values: dict,
                 threshold: float | None = None) -> dict:
    """Predict from the saved model alone - no explanation libraries needed."""
    from src.validation import to_model_frame, validate_observation

    check = validate_observation(values, core.feature_names)
    if not check.ok:
        raise ValueError("Invalid observation: " + "; ".join(check.errors))
    threshold = config.DECISION_THRESHOLD if threshold is None else threshold
    frame = to_model_frame(values, core.feature_names)
    probabilities = np.asarray(core.model.predict_proba(frame), dtype=float)[0]
    probability = float(probabilities[core.class_index])
    return {
        "probability_default": probability,
        "probability_no_default": float(1.0 - probability),
        "predicted_class": int(probability >= threshold),
        "predicted_label": config.CLASS_NAMES[int(probability >= threshold)],
        "threshold": float(threshold),
    }


def predict_single(bundle: InferenceBundle, values: dict,
                   threshold: float | None = None) -> dict:
    from src.validation import to_model_frame

    frame = to_model_frame(values, bundle.feature_names)
    return bundle.explainer.predict(frame, threshold=threshold)


def explain_single(bundle: InferenceBundle, values: dict,
                   num_samples: int | None = None, lime_seed: int | None = None,
                   threshold: float | None = None) -> dict:
    """Validate, predict and explain one observation end to end."""
    from src.validation import to_model_frame, validate_observation

    check = validate_observation(values, bundle.feature_names)
    if not check.ok:
        raise ValueError("Invalid observation: " + "; ".join(check.errors))
    frame = to_model_frame(values, bundle.feature_names)
    result = bundle.explainer.explain(
        frame, num_samples=num_samples, lime_seed=lime_seed, threshold=threshold
    )
    result["validation"] = check.as_dict()
    return result


def verify_reload(X_sample: pd.DataFrame, expected_probabilities: np.ndarray,
                  artifacts_dir: Path | None = None, tolerance: float = 1e-10) -> dict:
    """Reload the artifacts and confirm the predictions are unchanged."""
    core = load_core(artifacts_dir)
    frame = X_sample.loc[:, core.feature_names].astype(float)
    reloaded = np.asarray(core.model.predict_proba(frame),
                          dtype=float)[:, core.class_index]
    difference = float(np.max(np.abs(reloaded - np.asarray(expected_probabilities))))
    return {
        "n_checked": int(len(frame)),
        "max_absolute_difference": difference,
        "identical_within_tolerance": bool(difference <= tolerance),
        "tolerance": tolerance,
        "model_name": core.metadata.get("model_name"),
    }

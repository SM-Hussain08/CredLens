"""LIME and SHAP local explanations, with the diagnostics the brief requires.

Three rules hold everywhere in this module:

1. Both methods explain the SAME model output: the probability of class 1
   ("will default next month"). That is true even when the predicted class is 0.
2. Both methods report contributions against the ORIGINAL 19 input features, so
   a contribution can be read next to the value the user typed in.
3. The class-1 column is located through ``model.classes_``, never hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from src import config

PROBABILITY_SCALE = "probability of default (class 1), range 0-1"


# --------------------------------------------------------------- model wrapper
def positive_class_index(model) -> int:
    classes = list(getattr(model, "classes_", [0, 1]))
    if config.POSITIVE_CLASS not in classes:
        raise ValueError(f"Positive class {config.POSITIVE_CLASS} not in {classes}")
    return int(classes.index(config.POSITIVE_CLASS))


def make_predict_fn(model, feature_names: list[str]) -> Callable[[np.ndarray], np.ndarray]:
    """Array -> full probability matrix, in model.classes_ order.

    LIME hands us a plain numpy array of perturbed rows; the model was fitted on
    a named DataFrame, so we rebuild the frame with the correct column order.
    """
    names = list(feature_names)

    def predict_proba(array) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(array, dtype=float), columns=names)
        return np.asarray(model.predict_proba(frame), dtype=float)

    return predict_proba


def make_default_probability_fn(model, feature_names: list[str]):
    """Array -> probability of class 1 only (what SHAP's fallback explainer needs)."""
    predict_proba = make_predict_fn(model, feature_names)
    index = positive_class_index(model)

    def probability(array) -> np.ndarray:
        return predict_proba(array)[:, index]

    return probability


def as_frame(observation, feature_names: list[str]) -> pd.DataFrame:
    """Accept a Series, dict, 1-D array or single-row frame; return a 1-row frame."""
    names = list(feature_names)
    if isinstance(observation, pd.DataFrame):
        return observation.loc[:, names].astype(float).iloc[[0]]
    if isinstance(observation, pd.Series):
        return observation.reindex(names).astype(float).to_frame().T
    if isinstance(observation, dict):
        return pd.DataFrame([{name: float(observation[name]) for name in names}])
    array = np.asarray(observation, dtype=float).reshape(1, -1)
    if array.shape[1] != len(names):
        raise ValueError(f"Expected {len(names)} features, received {array.shape[1]}")
    return pd.DataFrame(array, columns=names)


# --------------------------------------------------------------- LIME
def build_lime_explainer(X_train: pd.DataFrame, seed: int | None = None,
                         feature_names: list[str] | None = None):
    """A LimeTabularExplainer fitted on training data only.

    The six repayment-status columns are declared categorical so that LIME does
    not perturb them into fractional payment statuses such as 1.37.
    """
    from lime.lime_tabular import LimeTabularExplainer

    seed = config.RANDOM_SEED if seed is None else seed
    feature_names = list(feature_names or X_train.columns)
    categorical = [feature_names.index(c) for c in config.REPAYMENT_FEATURES
                   if c in feature_names]

    return LimeTabularExplainer(
        training_data=X_train.loc[:, feature_names].to_numpy(dtype=float),
        feature_names=feature_names,
        class_names=list(config.CLASS_NAMES),
        categorical_features=categorical,
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )


def reset_lime_seed(explainer, seed: int):
    """Point the explainer (and its internals) at a fresh RNG.

    Used in the app so concurrent requests never share mutable random state.
    """
    rng = check_random_state(seed)
    explainer.random_state = rng
    for attribute in ("discretizer", "base"):
        inner = getattr(explainer, attribute, None)
        if inner is not None and hasattr(inner, "random_state"):
            inner.random_state = rng
    return explainer


def _lime_fidelity(explanation) -> float:
    """explanation.score is a float in most versions and a dict in some."""
    score = getattr(explanation, "score", np.nan)
    if isinstance(score, dict):
        score = list(score.values())[0] if score else np.nan
    return float(score)


def _lime_surrogate_output(explanation) -> float:
    value = getattr(explanation, "local_pred", np.nan)
    array = np.ravel(np.asarray(value, dtype=float))
    return float(array[0]) if array.size else float("nan")


def lime_explanation(explainer, observation, predict_fn, feature_names: list[str],
                     class_index: int, num_samples: int | None = None,
                     seed: int | None = None) -> dict:
    """Run LIME on one observation and collect the required diagnostics."""
    num_samples = config.LIME_NUM_SAMPLES if num_samples is None else num_samples
    feature_names = list(feature_names)
    if seed is not None:
        reset_lime_seed(explainer, seed)

    row = as_frame(observation, feature_names).to_numpy(dtype=float)[0]
    explanation = explainer.explain_instance(
        data_row=row,
        predict_fn=predict_fn,
        labels=(class_index,),
        num_features=len(feature_names),
        num_samples=num_samples,
    )

    # as_map() gives (column index, weight); as_list() gives the interval text in
    # the same order. Zipping them avoids parsing text to identify a feature.
    pairs = list(explanation.as_map()[class_index])
    texts = [text for text, _ in explanation.as_list(label=class_index)]
    weights, intervals = {}, {}
    for (index, weight), text in zip(pairs, texts):
        name = feature_names[int(index)]
        weights[name] = float(weight)
        intervals[name] = str(text)
    for name in feature_names:                     # features LIME gave no weight
        weights.setdefault(name, 0.0)
        intervals.setdefault(name, name)

    black_box = float(predict_fn(row.reshape(1, -1))[0, class_index])
    surrogate = _lime_surrogate_output(explanation)

    return {
        "weights": weights,
        "intervals": intervals,
        "fidelity_r2": _lime_fidelity(explanation),
        "black_box_probability": black_box,
        "surrogate_probability": surrogate,
        "local_prediction_error": abs(black_box - surrogate),
        "intercept": float(explanation.intercept[class_index]),
        "num_samples": int(num_samples),
        "seed": int(seed) if seed is not None else None,
    }


# --------------------------------------------------------------- SHAP
@dataclass
class ShapEngine:
    """Whatever SHAP explainer we ended up with, plus how it was built."""
    explainer: Any
    name: str
    feature_names: list[str]
    class_index: int
    multi_output: bool = False
    extra: dict = field(default_factory=dict)


def build_shap_explainer(model, background: pd.DataFrame, feature_names: list[str],
                         class_index: int | None = None,
                         verbose: bool = True) -> ShapEngine:
    """Prefer probability-space TreeSHAP; fall back to a model-agnostic explainer.

    The fallback is only used if the installed shap/model combination rejects
    probability output, and whichever engine is chosen is recorded in metadata so
    the app and the offline evaluation use exactly the same one.
    """
    import shap

    feature_names = list(feature_names)
    class_index = positive_class_index(model) if class_index is None else class_index
    background = background.loc[:, feature_names].astype(float)

    try:
        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation="interventional",
            model_output="probability",
        )
        engine = ShapEngine(explainer, "TreeExplainer(model_output='probability', "
                                       "feature_perturbation='interventional')",
                            feature_names, class_index)
        probe = shap_explanation(engine, background.iloc[[0]])
        reference = float(np.asarray(model.predict_proba(background.iloc[[0]]))[0, class_index])
        error = abs(probe["reconstructed_probability"] - reference)
        if not np.isfinite(error) or error > 1e-3:
            raise RuntimeError(
                f"probability-space TreeSHAP did not reconstruct the model output "
                f"(absolute error {error:.2e}); falling back"
            )
        if verbose:
            print(f"  SHAP engine: TreeExplainer (probability); "
                  f"reconstruction check {error:.2e}")
        return engine
    except Exception as error:                     # pragma: no cover - env specific
        if verbose:
            print(f"  TreeExplainer(probability) unavailable: {error}")
            print("  Falling back to the model-agnostic permutation explainer.")

    probability_fn = make_default_probability_fn(model, feature_names)
    masker = shap.maskers.Independent(background.to_numpy(dtype=float),
                                      max_samples=len(background))
    explainer = shap.explainers.Permutation(probability_fn, masker,
                                            feature_names=feature_names)
    return ShapEngine(
        explainer,
        "PermutationExplainer(class-1 probability, Independent masker)",
        feature_names, class_index, multi_output=False,
        extra={"approximate": True,
               "note": "Model-agnostic; additive but more expensive than TreeSHAP."},
    )


def _shap_values_and_base(explanation, n_features: int, class_index: int):
    """Normalise SHAP output to (values[F], base) for one observation.

    XGBoost binary returns one contribution vector; Random Forest adds a class
    dimension. Shapes are inspected rather than assumed.
    """
    values = np.asarray(explanation.values, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float)
    multi = False

    if values.ndim == 3:                  # (n, F, C)
        multi = True
        values = values[0, :, class_index]
    elif values.ndim == 2:
        if values.shape == (1, n_features):
            values = values[0]
        elif values.shape[0] == n_features:   # (F, C) for a single observation
            multi = True
            values = values[:, class_index]
        else:
            values = values[0]
    else:
        values = values.ravel()

    if values.shape[0] != n_features:
        raise ValueError(f"SHAP returned {values.shape[0]} values for "
                         f"{n_features} features")

    if base.ndim == 2:                    # (n, C)
        base_value = float(base[0, class_index])
    elif base.ndim == 1:
        base_value = float(base[class_index]) if (multi and base.shape[0] > 1) \
            else float(base[0])
    else:
        base_value = float(base)
    return values, base_value


def shap_explanation(engine: ShapEngine, observation) -> dict:
    """SHAP contributions plus the baseline / reconstruction / error diagnostics."""
    frame = as_frame(observation, engine.feature_names)
    try:
        explanation = engine.explainer(frame)
    except TypeError:                                   # pragma: no cover
        explanation = engine.explainer(frame.to_numpy(dtype=float))

    values, base_value = _shap_values_and_base(
        explanation, len(engine.feature_names), engine.class_index
    )
    reconstructed = base_value + float(values.sum())
    return {
        "values": {name: float(v) for name, v in zip(engine.feature_names, values)},
        "base_value": base_value,
        "reconstructed_probability": reconstructed,
        "engine": engine.name,
        "scale": PROBABILITY_SCALE,
    }


# --------------------------------------------------------------- agreement
def rank_by_absolute_importance(contributions: dict[str, float], k: int | None = None):
    """Features ordered by |contribution|; ties broken alphabetically (deterministic)."""
    ordered = sorted(contributions, key=lambda name: (-abs(contributions[name]), name))
    return ordered if k is None else ordered[:k]


def top_k_agreement(lime_values: dict[str, float], shap_values: dict[str, float],
                    k: int | None = None) -> dict:
    """Fraction of the two top-k lists that is shared (k = 3 for the brief)."""
    k = config.TOP_K if k is None else k
    lime_top = rank_by_absolute_importance(lime_values, k)
    shap_top = rank_by_absolute_importance(shap_values, k)
    shared = [name for name in lime_top if name in set(shap_top)]
    return {
        "k": k,
        "lime_top": lime_top,
        "shap_top": shap_top,
        "shared_features": shared,
        "agreement": len(shared) / k,
    }


def directional_agreement(lime_values: dict[str, float], shap_values: dict[str, float],
                          shared: list[str]) -> dict:
    """Sign agreement among the shared top-k features.

    Features where either contribution is exactly zero have no comparable
    direction and are excluded; if nothing is comparable the result is None
    (reported as N/A), not zero.
    """
    comparable, matching, detail = [], 0, {}
    for name in shared:
        lime_value, shap_value = lime_values[name], shap_values[name]
        if lime_value == 0.0 or shap_value == 0.0:
            detail[name] = "not comparable (zero contribution)"
            continue
        comparable.append(name)
        same = (lime_value > 0) == (shap_value > 0)
        matching += int(same)
        detail[name] = "same direction" if same else "opposite direction"
    return {
        "denominator": len(comparable),
        "matching": matching,
        "agreement": (matching / len(comparable)) if comparable else None,
        "per_feature": detail,
    }


# --------------------------------------------------------------- one-call API
@dataclass
class CredLensExplainer:
    """Bundles the model and both explainers behind one explain() call.

    The app and the offline evaluation both go through this class, which is how
    we guarantee they explain the same quantity with the same engines.
    """
    model: Any
    feature_names: list[str]
    lime_explainer: Any
    shap_engine: ShapEngine
    class_index: int
    predict_fn: Callable = field(default=None, repr=False)

    @classmethod
    def build(cls, model, X_train: pd.DataFrame, background: pd.DataFrame | None = None,
              feature_names: list[str] | None = None, seed: int | None = None,
              verbose: bool = True) -> "CredLensExplainer":
        feature_names = list(feature_names or X_train.columns)
        seed = config.RANDOM_SEED if seed is None else seed
        if background is None:
            size = min(config.SHAP_BACKGROUND_SIZE, len(X_train))
            background = X_train.sample(n=size, random_state=seed)
        class_index = positive_class_index(model)
        return cls(
            model=model,
            feature_names=feature_names,
            lime_explainer=build_lime_explainer(X_train, seed, feature_names),
            shap_engine=build_shap_explainer(model, background, feature_names,
                                             class_index, verbose=verbose),
            class_index=class_index,
            predict_fn=make_predict_fn(model, feature_names),
        )

    def __post_init__(self):
        if self.predict_fn is None:
            self.predict_fn = make_predict_fn(self.model, self.feature_names)

    # ------------------------------------------------------------------
    def predict(self, observation, threshold: float | None = None) -> dict:
        threshold = config.DECISION_THRESHOLD if threshold is None else threshold
        frame = as_frame(observation, self.feature_names)
        probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)[0]
        probability_default = float(probabilities[self.class_index])
        classes = list(getattr(self.model, "classes_", [0, 1]))
        return {
            "probability_default": probability_default,
            "probability_no_default": float(1.0 - probability_default),
            "class_probabilities": {
                str(config.CLASS_NAMES[int(c)]): float(p)
                for c, p in zip(classes, probabilities)
            },
            "predicted_class": int(probability_default >= threshold),
            "predicted_label": config.CLASS_NAMES[int(probability_default >= threshold)],
            "threshold": float(threshold),
        }

    def explain(self, observation, num_samples: int | None = None,
                lime_seed: int | None = None, threshold: float | None = None,
                top_k: int | None = None) -> dict:
        """Prediction + LIME + SHAP + agreement for a single observation."""
        frame = as_frame(observation, self.feature_names)
        lime_seed = config.RANDOM_SEED if lime_seed is None else lime_seed

        prediction = self.predict(frame, threshold=threshold)
        lime_part = lime_explanation(
            self.lime_explainer, frame, self.predict_fn, self.feature_names,
            self.class_index, num_samples=num_samples, seed=lime_seed,
        )
        shap_part = shap_explanation(self.shap_engine, frame)
        shap_part["absolute_reconstruction_error"] = abs(
            shap_part["reconstructed_probability"] - prediction["probability_default"]
        )

        overlap = top_k_agreement(lime_part["weights"], shap_part["values"], top_k)
        direction = directional_agreement(
            lime_part["weights"], shap_part["values"], overlap["shared_features"]
        )
        return {
            "inputs": {k: float(v) for k, v in frame.iloc[0].items()},
            "prediction": prediction,
            "lime": lime_part,
            "shap": shap_part,
            "agreement": {**overlap, "directional": direction},
            "scale": PROBABILITY_SCALE,
        }


def engine_metadata(engine: ShapEngine) -> dict:
    data = {k: v for k, v in asdict(engine).items() if k != "explainer"}
    data["scale"] = PROBABILITY_SCALE
    return data

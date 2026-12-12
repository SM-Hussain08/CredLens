"""Model definitions, default-parameter cross-validation and hyperparameter search.

Three models are compared, as the brief requires:
  * Logistic Regression - the interpretable baseline
  * Random Forest       - black box 1
  * XGBoost             - black box 2

Selection uses cross-validated ROC-AUC on the training partition only. The test
set is never touched in this module.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate

from src import config
from src.preprocessing import make_cv, make_logistic_pipeline

SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}
PRIMARY_METRIC = "roc_auc"


def xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except ImportError:
        return False


def build_model_specs(seed: int | None = None, include_xgboost: bool = True,
                      features: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Return the three (or two) model specifications and their search spaces.

    Grids are prefixed with ``model__`` for Logistic Regression because it is
    wrapped in a Pipeline; the tree models consume the original columns directly.
    """
    seed = config.RANDOM_SEED if seed is None else seed
    specs: dict[str, dict[str, Any]] = {
        "Logistic Regression": {
            "kind": "baseline",
            "estimator": make_logistic_pipeline(
                LogisticRegression(max_iter=2000, random_state=seed), features
            ),
            "search": "grid",
            "param_grid": {
                "model__C": [0.01, 0.1, 1, 10, 100],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "kind": "black_box",
            "estimator": RandomForestClassifier(random_state=seed, n_jobs=1),
            "search": "random",
            "n_iter": 12,
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "max_depth": [5, 10, 15, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 5],
                "class_weight": [None, "balanced"],
            },
        },
    }

    if include_xgboost:
        if not xgboost_available():
            raise ImportError(
                "xgboost is not installed. Install it (pip install xgboost) or run "
                "with --skip-xgboost, which does not satisfy the assignment."
            )
        from xgboost import XGBClassifier

        specs["XGBoost"] = {
            "kind": "black_box",
            "estimator": XGBClassifier(
                random_state=seed,
                n_jobs=1,
                eval_metric="logloss",
                tree_method="hist",
            ),
            "search": "random",
            "n_iter": 15,
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 4, 5, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.7, 0.8, 1.0],
                "reg_lambda": [1, 5, 10],
                "min_child_weight": [1, 3, 5],
            },
        }
    return specs


# ------------------------------------------------------------ default-params CV
def cross_validate_defaults(specs: dict[str, dict], X_train, y_train,
                            cv=None, n_jobs: int = 2) -> pd.DataFrame:
    """Cross-validate every model with its default settings.

    This is the 'before tuning' column of the comparison table, and it makes the
    effect of the hyperparameter search visible instead of assumed.
    """
    cv = make_cv() if cv is None else cv
    rows = []

    dummy = cross_validate(
        DummyClassifier(strategy="most_frequent"), X_train, y_train,
        cv=cv, scoring=SCORING, n_jobs=n_jobs,
    )
    rows.append(_summarise_cv("Majority-class baseline", dummy, "sanity_check"))

    for name, spec in specs.items():
        started = time.perf_counter()
        scores = cross_validate(
            spec["estimator"], X_train, y_train, cv=cv,
            scoring=SCORING, n_jobs=n_jobs, return_train_score=True,
        )
        row = _summarise_cv(name, scores, spec["kind"])
        row["wall_seconds"] = round(time.perf_counter() - started, 2)
        rows.append(row)
        print(f"  default CV  {name:22s} ROC-AUC = {row['cv_roc_auc_mean']:.4f}")

    return pd.DataFrame(rows)


def _summarise_cv(name: str, scores: dict, kind: str) -> dict:
    row = {"model": name, "kind": kind, "stage": "default_params"}
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        row[f"cv_{metric}_mean"] = float(np.mean(values))
        row[f"cv_{metric}_std"] = float(np.std(values))
    if "train_roc_auc" in scores:
        row["cv_roc_auc_train_mean"] = float(np.mean(scores["train_roc_auc"]))
    return row


# ------------------------------------------------------------ tuning
def tune_model(name: str, spec: dict, X_train, y_train, cv=None,
               n_jobs: int = 2, seed: int | None = None) -> dict:
    """Run the configured search for one model and return the fitted result."""
    cv = make_cv() if cv is None else cv
    seed = config.RANDOM_SEED if seed is None else seed

    if spec["search"] == "grid":
        search = GridSearchCV(
            spec["estimator"], spec["param_grid"], scoring=SCORING,
            refit=PRIMARY_METRIC, cv=cv, n_jobs=n_jobs, return_train_score=True,
        )
    else:
        search = RandomizedSearchCV(
            spec["estimator"], spec["param_grid"], n_iter=spec.get("n_iter", 12),
            scoring=SCORING, refit=PRIMARY_METRIC, cv=cv, n_jobs=n_jobs,
            random_state=seed, return_train_score=True,
        )

    started = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - started

    best_index = int(search.best_index_)
    results = pd.DataFrame(search.cv_results_)
    results.insert(0, "model", name)

    summary = {
        "model": name,
        "kind": spec["kind"],
        "stage": "tuned",
        "best_params": {k: _jsonable(v) for k, v in search.best_params_.items()},
        "n_configurations": int(len(results)),
        "fit_seconds": round(elapsed, 2),
    }
    for metric in SCORING:
        summary[f"cv_{metric}_mean"] = float(results.loc[best_index, f"mean_test_{metric}"])
        summary[f"cv_{metric}_std"] = float(results.loc[best_index, f"std_test_{metric}"])
    summary["cv_roc_auc_train_mean"] = float(
        results.loc[best_index, "mean_train_roc_auc"]
    )
    print(
        f"  tuned       {name:22s} ROC-AUC = {summary['cv_roc_auc_mean']:.4f} "
        f"(+/- {summary['cv_roc_auc_std']:.4f})  [{elapsed:.0f}s]"
    )
    return {
        "name": name,
        "kind": spec["kind"],
        "estimator": search.best_estimator_,
        "search": search,
        "cv_results": results,
        "summary": summary,
    }


def tune_all(specs: dict[str, dict], X_train, y_train, cv=None,
             n_jobs: int = 2, seed: int | None = None) -> dict[str, dict]:
    out = {}
    for name, spec in specs.items():
        out[name] = tune_model(name, spec, X_train, y_train, cv=cv,
                               n_jobs=n_jobs, seed=seed)
    return out


def select_black_box(tuned: dict[str, dict]) -> str:
    """Pick the black-box model with the best cross-validated ROC-AUC.

    Only cross-validation results are used - never test scores.
    """
    candidates = {
        name: result["summary"][f"cv_{PRIMARY_METRIC}_mean"]
        for name, result in tuned.items()
        if result["kind"] == "black_box"
    }
    if not candidates:
        raise ValueError("No black-box model was tuned; the brief requires one.")
    return max(candidates, key=candidates.get)


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    return str(value)

"""Predictive metrics on the held-out test set, plus the report figures."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from src import config, plotting


def positive_class_index(model) -> int:
    """Column of predict_proba that corresponds to 'will default' (class 1).

    Never hard-code 1: different estimators can order classes_ differently.
    """
    classes = list(getattr(model, "classes_", [0, 1]))
    if config.POSITIVE_CLASS not in classes:
        raise ValueError(f"Positive class {config.POSITIVE_CLASS} not in {classes}")
    return classes.index(config.POSITIVE_CLASS)


def predict_default_probability(model, X) -> np.ndarray:
    """Probability of class 1 for every row of X."""
    return np.asarray(model.predict_proba(X))[:, positive_class_index(model)]


def evaluate_model(model, X_test, y_test, threshold: float | None = None) -> dict:
    """All test-set metrics the brief asks for, as plain JSON-safe values."""
    threshold = config.DECISION_THRESHOLD if threshold is None else threshold
    probabilities = predict_default_probability(model, X_test)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    return {
        "threshold": float(threshold),
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "confusion_matrix": {
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp),
        },
        "classification_report": classification_report(
            y_test, predictions, target_names=config.CLASS_NAMES,
            output_dict=True, zero_division=0,
        ),
        "mean_predicted_probability": float(probabilities.mean()),
        "observed_default_rate": float(np.mean(y_test)),
    }


def curve_data(model, X_test, y_test) -> dict:
    probabilities = predict_default_probability(model, X_test)
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    return {
        "roc": (fpr, tpr, float(roc_auc_score(y_test, probabilities))),
        "pr": (recall, precision, float(average_precision_score(y_test, probabilities))),
    }


def comparison_table(default_cv: pd.DataFrame, tuned: dict,
                     test_metrics: dict[str, dict]) -> pd.DataFrame:
    """One row per model: default CV AUC, tuned CV AUC, and test-set metrics."""
    default_lookup = default_cv.set_index("model")["cv_roc_auc_mean"].to_dict()
    rows = []
    for name, result in tuned.items():
        summary = result["summary"]
        test = test_metrics.get(name, {})
        rows.append({
            "model": name,
            "kind": result["kind"],
            "cv_auc_default_params": default_lookup.get(name, np.nan),
            "cv_auc_tuned": summary["cv_roc_auc_mean"],
            "cv_auc_tuned_std": summary["cv_roc_auc_std"],
            "cv_average_precision": summary["cv_average_precision_mean"],
            "test_auc": test.get("roc_auc", np.nan),
            "test_average_precision": test.get("average_precision", np.nan),
            "test_accuracy": test.get("accuracy", np.nan),
            "test_precision": test.get("precision", np.nan),
            "test_recall": test.get("recall", np.nan),
            "test_f1": test.get("f1", np.nan),
            "test_brier": test.get("brier_score", np.nan),
            "fit_seconds": summary["fit_seconds"],
            "best_params": json.dumps(summary["best_params"]),
        })
    frame = pd.DataFrame(rows)
    return frame.sort_values("cv_auc_tuned", ascending=False).reset_index(drop=True)


def write_model_figures(curves: dict[str, dict], test_metrics: dict[str, dict],
                        comparison: pd.DataFrame, positive_rate: float,
                        final_model_name: str) -> dict[str, str]:
    """Save ROC, PR, confusion-matrix and comparison figures. Returns paths."""
    config.ensure_directories()
    paths = {}

    fig = plotting.roc_curves({n: c["roc"] for n, c in curves.items()})
    paths["roc_curves"] = str(plotting.save(fig, config.FIGURES_DIR / "roc_curves.png"))

    fig = plotting.pr_curves({n: c["pr"] for n, c in curves.items()}, positive_rate)
    paths["pr_curves"] = str(plotting.save(fig, config.FIGURES_DIR / "pr_curves.png"))

    matrix_dict = test_metrics[final_model_name]["confusion_matrix"]
    matrix = [[matrix_dict["true_negative"], matrix_dict["false_positive"]],
              [matrix_dict["false_negative"], matrix_dict["true_positive"]]]
    fig = plotting.confusion_matrix_figure(
        matrix, config.CLASS_NAMES,
        title=f"Confusion matrix - {final_model_name} (test set)",
    )
    paths["confusion_matrix"] = str(
        plotting.save(fig, config.FIGURES_DIR / "confusion_matrix.png")
    )

    fig = plotting.model_comparison_bars(
        comparison["model"].tolist(),
        comparison["cv_auc_tuned"].tolist(),
        comparison["test_auc"].tolist(),
    )
    paths["model_comparison"] = str(
        plotting.save(fig, config.FIGURES_DIR / "model_comparison.png")
    )
    return paths

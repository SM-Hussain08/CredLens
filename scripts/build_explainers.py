"""Rebuild and sanity-check the saved explainers without retraining the model.

    python -m scripts.build_explainers [--data-path PATH]

scripts.train_models already saves the explainers. This script exists so the
explainer step can be re-run on its own (for example after a package upgrade)
and so the checks below are recorded as their own experiment artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from src import config                                  # noqa: E402
from src.explainability import (                        # noqa: E402
    build_lime_explainer, build_shap_explainer, make_predict_fn,
    positive_class_index,
)
from src.prediction import load_bundle                   # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-check", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=2000)
    args = parser.parse_args(argv)

    print("Loading saved artifacts (the model is not refitted)")
    bundle = load_bundle(verbose=True)
    model = bundle.model
    features = bundle.feature_names
    class_index = positive_class_index(model)

    training = pd.read_csv(config.LIME_BACKGROUND_PATH).loc[:, features].astype(float)
    background = pd.read_csv(config.SHAP_BACKGROUND_PATH).loc[:, features].astype(float)

    print("Rebuilding the LIME explainer from the saved training statistics")
    lime_explainer = build_lime_explainer(training, config.RANDOM_SEED, features)
    print("Rebuilding the SHAP explainer against the saved model")
    shap_engine = build_shap_explainer(model, background, features, class_index)

    bundle.explainer.lime_explainer = lime_explainer
    bundle.explainer.shap_engine = shap_engine
    bundle.explainer.predict_fn = make_predict_fn(model, features)

    print(f"Checking {args.n_check} training rows")
    checks = []
    for position in range(min(args.n_check, len(training))):
        row = training.iloc[[position]]
        result = bundle.explainer.explain(row, num_samples=args.num_samples)
        checks.append({
            "row": position,
            "probability_default": result["prediction"]["probability_default"],
            "lime_fidelity_r2": result["lime"]["fidelity_r2"],
            "lime_local_prediction_error": result["lime"]["local_prediction_error"],
            "shap_base_value": result["shap"]["base_value"],
            "shap_absolute_reconstruction_error":
                result["shap"]["absolute_reconstruction_error"],
            "n_lime_weights": len(result["lime"]["weights"]),
            "n_shap_values": len(result["shap"]["values"]),
            "top3_agreement": result["agreement"]["agreement"],
        })
        print(f"  row {position}: p = {checks[-1]['probability_default']:.4f}, "
              f"LIME R2 = {checks[-1]['lime_fidelity_r2']:.3f}, "
              f"SHAP error = "
              f"{checks[-1]['shap_absolute_reconstruction_error']:.2e}")

    errors = [c["shap_absolute_reconstruction_error"] for c in checks]
    report = {
        "model_name": bundle.metadata.get("model_name"),
        "shap_engine": shap_engine.name,
        "lime": {
            "num_samples_used_for_check": args.num_samples,
            "categorical_features": list(config.REPAYMENT_FEATURES),
            "discretize_continuous": True,
            "seed": config.RANDOM_SEED,
        },
        "explained_output": "probability of class 1 (default next month)",
        "feature_order": features,
        "all_features_explained": all(
            c["n_lime_weights"] == len(features) and c["n_shap_values"] == len(features)
            for c in checks
        ),
        "max_shap_reconstruction_error": float(np.max(errors)),
        "checks": checks,
        "notes": bundle.notes,
    }
    path = config.EXPERIMENTS_DIR / "explainer_build_check.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWritten to {path}")
    print(f"Largest SHAP reconstruction error: "
          f"{report['max_shap_reconstruction_error']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

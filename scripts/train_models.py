"""Train, tune, evaluate and save the models.

    python -m scripts.train_models [--data-path PATH] [--n-jobs 2] [--quick]

Order of operations (this order is what prevents leakage):
  1. split the data            4. evaluate the tuned models on the test set once
  2. cross-validate defaults   5. select the black-box model from CV results
  3. tune with CV on train     6. build and save explainers and artifacts
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                      # noqa: E402

from src import config                                   # noqa: E402
from src.evaluation import (                             # noqa: E402
    comparison_table, curve_data, evaluate_model,
    predict_default_probability, write_model_figures,
)
from src.experiment_tracking import RunRecorder          # noqa: E402
from src.explainability import CredLensExplainer         # noqa: E402
from src.pipeline import prepare_data                    # noqa: E402
from src.preprocessing import make_cv                    # noqa: E402
from src.prediction import build_metadata, save_artifacts  # noqa: E402
from src.training import (                               # noqa: E402
    build_model_specs, cross_validate_defaults, select_black_box, tune_all,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--n-jobs", type=int, default=2,
                        help="parallel CV jobs; keep small to avoid oversubscription")
    parser.add_argument("--skip-xgboost", action="store_true",
                        help="debug only - the assignment requires two black boxes")
    parser.add_argument("--quick", action="store_true",
                        help="fewer search configurations, for a smoke test")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    config.ensure_directories()
    recorder = RunRecorder(enabled=not args.no_mlflow)

    print("[1/6] Preparing data")
    data = prepare_data(args.data_path)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    specs = build_model_specs(include_xgboost=not args.skip_xgboost,
                              features=list(X_train.columns))
    if args.quick:
        for spec in specs.values():
            spec["n_iter"] = 3
            if spec["search"] == "grid":
                spec["param_grid"] = {"model__C": [0.1, 1],
                                      "model__class_weight": [None]}

    cv = make_cv()
    print(f"\n[2/6] Cross-validating default settings "
          f"({config.CV_FOLDS}-fold stratified)")
    default_cv = cross_validate_defaults(specs, X_train, y_train, cv=cv,
                                         n_jobs=args.n_jobs)

    print("\n[3/6] Hyperparameter search (training partition only)")
    tuned = tune_all(specs, X_train, y_train, cv=cv, n_jobs=args.n_jobs)

    final_name = select_black_box(tuned)
    print(f"\n  Black-box model selected from CV results: {final_name}")

    print("\n[4/6] Held-out test evaluation (one pass, after selection)")
    test_metrics, curves = {}, {}
    for name, result in tuned.items():
        metrics = evaluate_model(result["estimator"], X_test, y_test)
        test_metrics[name] = metrics
        curves[name] = curve_data(result["estimator"], X_test, y_test)
        print(f"  {name:22s} test AUC = {metrics['roc_auc']:.4f}  "
              f"acc = {metrics['accuracy']:.4f}  recall = {metrics['recall']:.4f}")

    comparison = comparison_table(default_cv, tuned, test_metrics)
    comparison.to_csv(config.EXPERIMENTS_DIR / "model_comparison.csv", index=False)
    pd.concat([result["cv_results"] for result in tuned.values()],
              ignore_index=True).to_csv(
        config.EXPERIMENTS_DIR / "tuning_results.csv", index=False)
    default_cv.to_csv(config.EXPERIMENTS_DIR / "default_params_cv.csv", index=False)

    for name, result in tuned.items():
        with recorder.run(name) as run:
            run.log_params({"model": name, "random_state": config.RANDOM_SEED,
                            "n_features": X_train.shape[1],
                            "cv_folds": config.CV_FOLDS,
                            **result["summary"]["best_params"]})
            run.log_metrics({
                "cv_roc_auc": result["summary"]["cv_roc_auc_mean"],
                "cv_roc_auc_std": result["summary"]["cv_roc_auc_std"],
                "cv_average_precision": result["summary"]["cv_average_precision_mean"],
                "fit_seconds": result["summary"]["fit_seconds"],
                **{f"test_{k}": v for k, v in test_metrics[name].items()
                   if isinstance(v, (int, float))},
            })
    recorder.export()

    final_model = tuned[final_name]["estimator"]
    baseline_model = tuned["Logistic Regression"]["estimator"]

    figures = write_model_figures(curves, test_metrics, comparison,
                                 float(y_test.mean()), final_name)

    print("\n[5/6] Building LIME and SHAP explainers on the selected model")
    background = X_train.sample(
        n=min(config.SHAP_BACKGROUND_SIZE, len(X_train)),
        random_state=config.RANDOM_SEED,
    )
    explainer = CredLensExplainer.build(final_model, X_train, background=background)

    metrics_payload = {
        "final_model": final_name,
        "selection_metric": "cross-validated ROC-AUC on the training partition",
        "decision_threshold": config.DECISION_THRESHOLD,
        "test": test_metrics,
        "cv_default_params": json.loads(default_cv.to_json(orient="records")),
        "cv_tuned": {name: result["summary"] for name, result in tuned.items()},
        "comparison_table": json.loads(comparison.to_json(orient="records")),
        "figures": figures,
        "data": {
            "path": data["data_path"],
            "sha256": data["checksum"],
            "audit_rows": data["audit"]["n_rows"],
            "class_balance": data["class_balance"],
            "leakage_check": data["leakage_check"],
            "cleaning": data["clean_log"],
        },
    }
    metadata = build_metadata(
        model_name=final_name,
        model=final_model,
        X_train=X_train,
        shap_engine=explainer.shap_engine,
        best_params=tuned[final_name]["summary"]["best_params"],
        dataset_checksum=data["checksum"],
        extra={
            "baseline_model": "Logistic Regression",
            "selection_rule": "highest cross-validated ROC-AUC among black-box models",
            "test_roc_auc": test_metrics[final_name]["roc_auc"],
        },
    )
    written = save_artifacts(
        model=final_model, X_train=X_train, background=background,
        shap_engine=explainer.shap_engine, lime_explainer=explainer.lime_explainer,
        metadata=metadata, metrics=metrics_payload, baseline_model=baseline_model,
    )
    print("  saved:", ", ".join(sorted(written)))

    print("\n[6/6] Verifying the artifacts reload in a fresh Python process")
    # Five real held-out customers, committed so the deployed app can offer
    # demo profiles that are genuine observations rather than invented numbers.
    X_test.sample(n=min(5, len(X_test)), random_state=config.RANDOM_SEED).to_csv(
        config.ARTIFACTS_DIR / "demo_profiles.csv", index=True)

    sample = X_test.head(50)
    expected = predict_default_probability(final_model, sample)
    sample.to_csv(config.ARTIFACTS_DIR / "reload_check_sample.csv", index=True)
    pd.Series(expected, index=sample.index, name="probability").to_csv(
        config.ARTIFACTS_DIR / "reload_check_expected.csv")

    completed = subprocess.run(
        [sys.executable, "-m", "scripts.verify_artifacts"],
        cwd=str(config.ROOT), capture_output=True, text=True,
    )
    print(completed.stdout.strip() or completed.stderr.strip())
    if completed.returncode != 0:
        print("  WARNING: fresh-process verification failed; see the output above.")

    print(f"\nDone. Final model: {final_name} "
          f"(test ROC-AUC {test_metrics[final_name]['roc_auc']:.4f})")
    print(f"Experiment records: {config.EXPERIMENTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

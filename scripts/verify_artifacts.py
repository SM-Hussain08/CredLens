"""Reload the saved artifacts in a fresh process and check they still work.

    python -m scripts.verify_artifacts

Proves two things the brief cares about: inference uses saved artifacts only,
and the reloaded model gives identical predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402

from src import config                               # noqa: E402
from src.prediction import load_bundle               # noqa: E402


def main() -> int:
    sample_path = config.ARTIFACTS_DIR / "reload_check_sample.csv"
    expected_path = config.ARTIFACTS_DIR / "reload_check_expected.csv"
    if not sample_path.exists():
        print("  No reload-check sample found; run scripts.train_models first.")
        return 1

    sample = pd.read_csv(sample_path, index_col=0)
    expected = pd.read_csv(expected_path, index_col=0)["probability"].to_numpy()

    bundle = load_bundle(verbose=False)
    frame = sample.loc[:, bundle.feature_names].astype(float)
    index = bundle.explainer.class_index
    reloaded = np.asarray(bundle.model.predict_proba(frame), dtype=float)[:, index]
    difference = float(np.max(np.abs(reloaded - expected)))

    first = frame.iloc[[0]]
    result = bundle.explainer.explain(first, num_samples=1000)
    shap_error = result["shap"]["absolute_reconstruction_error"]

    # XGBoost serialises leaf values at reduced precision, so a reload differs in
    # the last few significant digits. 1e-6 is far below anything that can change a
    # decision at a 0.50 threshold, and the raw difference is reported regardless.
    tolerance = 1e-6
    report = {
        "model_name": bundle.metadata.get("model_name"),
        "tolerance": tolerance,
        "n_predictions_checked": int(len(frame)),
        "max_absolute_prediction_difference": difference,
        "predictions_identical": bool(difference <= tolerance),
        "lime_fidelity_r2_on_first_row": result["lime"]["fidelity_r2"],
        "shap_absolute_reconstruction_error_on_first_row": shap_error,
        "shap_engine": result["shap"]["engine"],
        "explained_scale": result["scale"],
        "notes": bundle.notes,
    }
    path = config.EXPERIMENTS_DIR / "artifact_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"  reloaded {report['model_name']} from artifacts/")
    print(f"  max prediction difference over {len(frame)} rows: {difference:.2e} "
          f"(tolerance {tolerance:.0e})")
    print(f"  LIME R2 on the first row: {result['lime']['fidelity_r2']:.3f}")
    print(f"  SHAP reconstruction error: {shap_error:.2e}")
    print(f"  written to {path}")
    return 0 if report["predictions_identical"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Environment check: run this first.

    python -m scripts.preflight

Confirms the packages import, that XGBoost trains, that LIME returns the
diagnostics this project reads, and that probability-space TreeSHAP reconstructs
the model output. It uses a tiny synthetic problem, so it finishes in seconds and
touches none of the real data or artifacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from src import config                                  # noqa: E402

CHECKS: list[tuple[str, bool, str, bool]] = []


def record(name: str, ok, detail: str = "", required: bool = True) -> bool:
    ok = bool(ok)          # numpy booleans are not JSON-serialisable
    CHECKS.append((name, ok, detail, required))
    status = "PASS" if ok else ("FAIL" if required else "NOTE")
    print(f"  [{status}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def main() -> int:
    print("CredLens preflight\n")
    print("Packages")
    from src.prediction import package_versions

    versions = package_versions()
    required = ["numpy", "pandas", "scipy", "sklearn", "xgboost", "lime", "shap",
                "joblib", "matplotlib", "streamlit"]
    for name in required:
        record(f"{name} {versions.get(name)}", versions.get(name) != "not installed")

    print("\nRaw data")
    # Informational: the next pipeline stage downloads it, and every script
    # also accepts --data-path, so a missing file here is not a failure.
    record(f"raw file present at {config.RAW_FILE.relative_to(config.ROOT)}",
           config.RAW_FILE.exists(),
           "" if config.RAW_FILE.exists() else "run python scripts/download_data.py",
           required=False)

    missing = [n for n in required if versions.get(n) == "not installed"]
    if missing:
        print(f"\nCannot run the library checks: {', '.join(missing)} missing.")
        return _finish()

    print("\nLibrary behaviour on a tiny synthetic problem")
    # Plausible values, so the validation checks below exercise the real rules
    # rather than tripping over impossible probe data.
    rng = np.random.default_rng(config.RANDOM_SEED)
    n = 400
    frame = pd.DataFrame(index=range(n))
    frame["LIMIT_BAL"] = rng.choice([20000.0, 80000.0, 200000.0, 400000.0], n)
    for column in config.REPAYMENT_FEATURES:
        frame[column] = rng.integers(-2, 4, size=n).astype(float)
    for column in config.BILL_FEATURES:
        frame[column] = np.round(rng.gamma(2.0, 15000.0, n), 0)
    for column in config.PAYMENT_FEATURES:
        frame[column] = np.round(rng.gamma(1.5, 4000.0, n), 0)
    frame = frame[list(config.FEATURES)]

    utilisation = frame["BILL_AMT1"] / frame["LIMIT_BAL"]
    y = ((frame["PAY_0"] > 0) | (utilisation > 1.2)).astype(int)

    from xgboost import XGBClassifier

    model = XGBClassifier(n_estimators=40, max_depth=3, random_state=config.RANDOM_SEED,
                          n_jobs=1, eval_metric="logloss", tree_method="hist")
    model.fit(frame, y)
    record("XGBoost trains and exposes classes_",
           list(model.classes_) == [0, 1], f"classes_ = {list(model.classes_)}")

    from src.explainability import CredLensExplainer

    try:
        explainer = CredLensExplainer.build(model, frame,
                                           background=frame.head(50), verbose=False)
        record("explainers build", True, explainer.shap_engine.name)
    except Exception as error:
        record("explainers build", False, str(error))
        return _finish()

    result = explainer.explain(frame.iloc[[0]], num_samples=1000)
    record("LIME returns a finite weighted R2",
           np.isfinite(result["lime"]["fidelity_r2"]),
           f"R2 = {result['lime']['fidelity_r2']:.3f}")
    record("LIME returns a weight for every original feature",
           len(result["lime"]["weights"]) == len(config.FEATURES),
           f"{len(result['lime']['weights'])} weights")
    record("LIME reports the local surrogate output",
           np.isfinite(result["lime"]["surrogate_probability"]),
           f"surrogate = {result['lime']['surrogate_probability']:.4f} vs "
           f"model {result['prediction']['probability_default']:.4f}")
    error = result["shap"]["absolute_reconstruction_error"]
    record("SHAP reconstructs the model probability (additivity)",
           error < 1e-3, f"absolute error = {error:.2e}")
    record("SHAP explains the probability scale",
           "probability" in result["shap"]["scale"], result["shap"]["scale"])
    record("agreement is computed over the original features",
           set(result["agreement"]["lime_top"]) <= set(config.FEATURES),
           f"LIME top-3 = {result['agreement']['lime_top']}")

    from src.validation import validate_observation

    good = {name: float(frame.iloc[0][name]) for name in config.FEATURES}
    record("validation accepts a well-formed observation",
           validate_observation(good).ok)
    bad = dict(good, PAY_0=42)
    record("validation rejects an invalid repayment code",
           not validate_observation(bad).ok)
    negative_bill = dict(good, BILL_AMT1=-5000.0)
    record("validation accepts a legitimate negative bill amount",
           validate_observation(negative_bill).ok)
    return _finish()


def _finish() -> int:
    failures = [name for name, ok, _, required in CHECKS if not ok and required]
    notes = [name for name, ok, _, required in CHECKS if not ok and not required]
    payload = {
        "checks": [{"name": n, "passed": ok, "detail": d, "required": r}
                   for n, ok, d, r in CHECKS],
        "n_passed": sum(1 for _, ok, _, _ in CHECKS if ok),
        "n_failed": len(failures),
        "failed": failures,
        "notes": notes,
    }
    config.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EXPERIMENTS_DIR / "preflight.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n{payload['n_passed']} passed, {payload['n_failed']} failed, "
          f"{len(notes)} note(s) -> {path}")
    if failures:
        print("Fix these before running the pipeline:")
        for name in failures:
            print(f"  - {name}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

# CredLens — Explainable Credit Risk Intelligence

Predicts whether a credit-card customer will miss their next monthly payment,
explains **why** with LIME and SHAP, and measures **how far those explanations
can be trusted**.

*Introduction to Machine Learning — Project 2: Building and Deploying an
Explainable ML Application.*

- **Deployed app:** _add the Streamlit Community Cloud URL here_
- **Repository:** https://github.com/SM-Hussain08/CredLens

---

## What this project does

| | |
| --- | --- |
| **Problem** | Binary classification: will this customer default next month? |
| **Dataset** | UCI *Default of Credit Card Clients* — 30,000 customers, 19 financial predictors |
| **Models** | Logistic Regression (interpretable baseline) vs Random Forest and XGBoost (black boxes) |
| **Explanations** | LIME and SHAP, both on the **probability of class 1**, both mapped to the original 19 features |
| **Diagnostics** | LIME weighted local fidelity R² and surrogate output; SHAP baseline, reconstruction and absolute error; top-3 and directional agreement |
| **Reliability study** | 50 random held-out cases (first 30 summarised separately), three representative cases, five-seed LIME stability |
| **Deployment** | Streamlit app that loads saved artifacts and **never retrains the model** |

Dataset citation: Yeh, I. (2009). *Default of Credit Card Clients.* UCI Machine
Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0)

---

## Quick start

### 1. Prerequisites

Python 3.13 (3.11+ works). CPU only — no GPU, Docker, Java or WSL needed.

### 2. Environment

**Windows (PowerShell)**

```powershell
git clone https://github.com/SM-Hussain08/CredLens.git
cd CredLens
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check
```

**Linux / macOS**

```bash
git clone https://github.com/SM-Hussain08/CredLens.git
cd CredLens
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

`requirements.txt` is the runtime set used by the deployed app.
`requirements-dev.txt` adds MLflow, Jupyter, pytest and the Markdown renderer.

### 3. Check the environment before anything else

```bash
python -m scripts.preflight
```

This confirms the packages import, that XGBoost trains, that LIME returns the
diagnostics the project reads, and that **probability-space TreeSHAP
reconstructs the model output** on a tiny synthetic problem. It writes
`experiments/preflight.json`. Fix any FAIL before continuing.

### 4. Run everything

```bash
python -m scripts.run_all
```

That runs the whole pipeline in order and stops at the first failure.
Expect roughly **15–40 minutes** on a laptop, almost all of it in the Random
Forest search. Use `--quick` for a fast smoke test (small search, 10 evaluation
cases) — the results are not submission-quality.

Or run the stages yourself:

| Step | Command | Produces |
| --- | --- | --- |
| 1 | `python scripts/download_data.py` | `data/raw/credit_card_default.xls` + SHA256 |
| 2 | `python -m scripts.run_eda` | `experiments/data_audit.json`, EDA figures |
| 3 | `python -m scripts.train_models` | `artifacts/*`, `experiments/model_comparison.csv`, `tuning_results.csv`, model figures |
| 4 | `python -m scripts.build_explainers` | `experiments/explainer_build_check.json` |
| 5 | `python -m scripts.evaluate_explanations` | `explanation_results.csv`, `explanation_summary.json`, `case_analysis.json`, `seed_stability.csv`, explanation figures |
| 6 | `python -m pytest` | test results |
| 7 | `python -m scripts.build_report` | `reports/CredLens_Report.md` and `.html` |
| 8 | `python -m streamlit run app.py` | the app at http://localhost:8501 |

Useful flags:

```bash
python -m scripts.train_models --n-jobs 4          # more parallel CV workers
python -m scripts.evaluate_explanations --n 50 --num-samples 5000
python -m scripts.evaluate_explanations --seed-case 12345   # pick the seed-test row
python -m scripts.verify_artifacts                 # fresh-process reload check
```

### 5. If the download is blocked

Fetch the zip manually from
<https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>,
extract the `.xls`, and save it as `data/raw/credit_card_default.xls`. Every
script also accepts `--data-path /path/to/file.xls`.

---

## Repository layout

```
CredLens/
├── app.py                         Streamlit application (loads artifacts only)
├── src/
│   ├── config.py                  paths, seed, feature order, target, codes
│   ├── data_loader.py             read the Excel file, checksum, data audit
│   ├── preprocessing.py           cleaning, split, leakage checks, transforms
│   ├── pipeline.py                load → audit → clean → split, in one place
│   ├── training.py                model specs, default-params CV, tuning
│   ├── evaluation.py              test metrics and the model figures
│   ├── explainability.py          LIME, SHAP, diagnostics, agreement
│   ├── explanation_evaluation.py  the 50-case study, cases, seed stability
│   ├── prediction.py              artifact save/load and single-row inference
│   ├── validation.py              user-input validation
│   ├── plain_language.py          deterministic non-technical summaries
│   ├── plotting.py                shared chart style and every figure
│   └── experiment_tracking.py     MLflow with a no-op fallback
├── scripts/                       one runnable stage each (see the table above)
├── tests/                         pytest suite + synthetic data + test doubles
├── notebooks/                     01 EDA · 02 baseline · 03 experiments · 04 explanations
├── configs/model_config.yaml      the experiment settings, in one readable file
├── artifacts/                     saved model, explainer inputs, metadata, metrics
├── experiments/                   every recorded result the report quotes
├── reports/                       report_inputs.yaml, generated report, figures/
└── requirements.txt / -dev.txt    pinned dependencies
```

---

## Saved artifacts

`scripts/train_models.py` writes these, and the app loads them:

| File | Contents |
| --- | --- |
| `model.joblib` | the selected black-box model |
| `baseline_model.joblib` | the tuned Logistic Regression pipeline, for comparison |
| `lime_explainer.pkl` | the fitted LIME explainer |
| `shap_explainer.pkl` | the fitted SHAP explainer |
| `lime_training_data.csv.gz` | training rows, so LIME can be rebuilt if the pickle will not load |
| `shap_background.csv` | the 100-row training background for SHAP |
| `metadata.json` | model name and class, feature order, class order and class-1 index, threshold, seed, SHAP engine, dataset checksum, training ranges, package versions |
| `model_metrics.json` | every recorded metric and the comparison table |
| `split_indices.json` | the exact train/test row indices |

**Reload behaviour.** The app prefers the pickled explainers. If a pickle will
not load (a package upgrade, a different OS), it rebuilds the explainer from
`lime_training_data.csv.gz` / `shap_background.csv` and says so in the load
notes on the **About** page. Rebuilding an *explainer* is not retraining the
*model* — the model is always `joblib.load`ed, never fitted.

If the artifacts grow past what you want in Git, attach them to a GitHub Release
and document the download in this README; the pipeline regenerates them exactly
from the committed code, the recorded seed and the dataset checksum.

---

## Reproducibility

- One seed (`RANDOM_SEED = 42` in `src/config.py`) drives the split, the CV
  folds, the hyperparameter search, the SHAP background and LIME.
- `artifacts/split_indices.json` stores the exact row indices of both partitions
  plus the dataset SHA256.
- `metadata.json` records the package versions the artifacts were built with.
- `experiments/` holds every number the report quotes, so a claim can always be
  traced to a file.
- MLflow runs are logged to `sqlite:///mlflow.db` when MLflow is installed
  (`mlflow ui --backend-store-uri sqlite:///mlflow.db`), and the same runs are
  exported to `experiments/mlflow_runs.json` so the record does not depend on a
  local database.

---

## Tests

```bash
python -m pytest            # the whole suite
python -m pytest -v -k explain
```

The suite covers feature count and order, target/ID exclusion, disjoint and
reproducible splits, scaler fitting inside the pipeline, artifact round-trip
(including a reload in a genuinely fresh interpreter), class-1 mapping, SHAP
array-shape handling for both single-output and per-class models, SHAP
additivity, LIME diagnostic extraction, top-3 agreement at 0/3, 1/3, 2/3 and
3/3, directional agreement including the not-comparable case, input validation
(invalid codes rejected, negative bills accepted), the reliability study, and
the seed-stability harness.

Tests that need `lime` or `shap` skip themselves where those are not installed;
the wrapper logic is still exercised through stand-ins in `tests/doubles.py`.

---

## Deploying to Streamlit Community Cloud

1. Commit the code, `requirements.txt` and the `artifacts/` files, and push.
2. Go to <https://share.streamlit.io>, sign in with GitHub and authorise access
   to the repository.
3. Create an app from the correct branch with **`app.py`** as the entry point,
   and pick the Python version closest to the one you trained with.
4. Deploy, read the build log, and test several profiles on the hosted app —
   including an invalid one and a negative bill amount.
5. Confirm the instructor can open both the app and the repository.

Notes:

- Keep `requirements.txt` (not `-dev`) as the cloud dependency file.
- If a pin fails to build on the cloud, relax that one line and **retrain**, so
  the artifacts and the runtime agree.
- Never work around a deployment problem by retraining at request time.

---

## Limitations

The dataset describes customers in Taiwan in 2005; nothing justifies assuming
the relationships hold elsewhere or today. Predicted probabilities are model
estimates. LIME and SHAP describe how **this model** responds to these inputs —
not what causes a default. LIME perturbs features independently, so with
correlated monthly balances some perturbed rows are financially impossible, and
LIME's answer varies with its random seed (quantified in the report). SHAP's
baseline depends on the chosen background sample, and a near-zero reconstruction
error proves additivity, not accuracy. Excluding the demographic columns does
not make the model fair: the financial features can act as proxies.

**CredLens is a student project for studying explainability. It is not a lending
decision system and must not be used to assess a real person's credit.**

---

## Team and AI declaration

Fill in `reports/report_inputs.yaml` with team members, individual
contributions, the deployed URL and the declaration of AI tool use, then run
`python -m scripts.build_report` — the report picks them up.

# CredLens — task checklist

Tick these against the original assignment PDF before submitting.

## Setup
- [ ] Both team members can clone the repo and run `python -m scripts.preflight`
      with no FAIL lines
- [ ] `data/raw/credit_card_default.xls` downloaded; SHA256 recorded and
      identical for both members

## 1. Dataset and model development
- [ ] Public dataset, ≥ 25,000 rows, > 15 useful original predictors
- [ ] EDA run; every important figure has an evidence-based interpretation
- [ ] Cleaning decisions documented (negative bills kept, undocumented codes
      kept, duplicate profiles kept)
- [ ] Logistic Regression, Random Forest and XGBoost trained and compared
- [ ] Systematic hyperparameter search; `experiments/tuning_results.csv` saved
- [ ] Model selected on cross-validated ROC-AUC, not on test scores
- [ ] Held-out test metrics reported once
- [ ] No leakage: split before fitting, scaler inside the pipeline, threshold
      frozen before test evaluation
- [ ] Accuracy vs interpretability discussed honestly

## 2. Web application and explainability
- [ ] Single observation accepted, with all 19 inputs
- [ ] Input validation: invalid codes rejected, negative bills accepted, nothing
      silently changed
- [ ] Predicted class **and** both class probabilities shown
- [ ] LIME visualisation + weighted R² + black-box and surrogate outputs
- [ ] SHAP visualisation + expected value + reconstruction + absolute error
- [ ] Output scale stated explicitly (probability)
- [ ] Both methods explain the same output and map to the original features
- [ ] Top-3 agreement and directional agreement (N/A where not comparable)
- [ ] Plain-language interpretation with limitations

## 3. Evaluation of explanations
- [ ] 50 random held-out observations evaluated; first 30 summarised separately
- [ ] Mean, median, SD, min, max for fidelity, reconstruction error and
      agreement
- [ ] Three representative cases discussed (or the nearest case, with the
      deviation declared)
- [ ] Five-seed LIME experiment on one observation, with a stability discussion

## 4. Deployment and MLOps
- [ ] App loads saved artifacts; the predictive model is never retrained
- [ ] `python -m scripts.verify_artifacts` passes in a fresh process
- [ ] GitHub repo contains code, experiment records, artifacts (or retrieval
      instructions), pinned dependencies and this README
- [ ] App deployed on a free host and reachable by the instructor

## 5. Report
- [ ] `reports/report_inputs.yaml` filled in (team, roll numbers,
      contributions, links, AI declaration, deployment challenges)
- [ ] `python -m scripts.build_report` run after the final pipeline run
- [ ] Zero `TODO` left in `reports/CredLens_Report.md`
- [ ] App screenshots added
- [ ] Both links verified from a logged-out browser
- [ ] Original assignment PDF checked line by line

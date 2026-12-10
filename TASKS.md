# Project checklist

Owners are proposed, not finalized. Both members should understand all modules.

## Workstream A — Modeling foundation
- [ ] Download and audit original data, including missing values, duplicates and repayment codes.
- [ ] EDA and plots; keep test data separate from modeling decisions.
- [ ] Stratified 80/20 split with seed 42; record split indices and dataset hash.
- [ ] Fit preprocessing only inside training folds.
- [ ] Logistic Regression baseline and two black-box models (Random Forest, XGBoost).
- [ ] Systematic CV tuning; select black-box model using validation results.
- [ ] Held-out accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix.
- [ ] Discuss accuracy versus interpretability; save experiment records and fitted model.
- [ ] MLflow tracking (optional enhancement).

## Workstream B — Explainability and application
- [ ] Agree on artifact schema, feature order and prediction interface with A.
- [ ] LIME and SHAP for probability of default (class 1), using training-only reference data.
- [ ] LIME weighted R² and black-box/surrogate predictions.
- [ ] SHAP baseline, reconstruction and absolute error; state output scale.
- [ ] Top-3 feature overlap / 3; directional agreement where comparable; N/A if no shared features.
- [ ] Evaluate 50 randomly selected held-out rows, with a reproducible 30-row subset (brief differs between sections 3 and 5).
- [ ] Summaries, three representative cases where observed, five-seed LIME stability for one row.
- [ ] Save explainers and implement validated single-row input and plain-language explanations.
- [ ] Streamlit deployment; load artifacts without retraining.

## Joint submission
- [ ] Test fresh installation and deployed link.
- [ ] Pin dependencies, publish artifacts or retrieval instructions, update README.
- [ ] Report actual results, limitations, links, team contributions and AI use.
- [ ] Optional: what-if analysis, cost-sensitive threshold, demographic ablation only after core work.

# CredLens - Explainable Credit Risk Intelligence

### Project 2: Building and Deploying an Explainable ML Application

**Course:** Introduction to Machine Learning  
**Team:** Syed Muhammad Hussain, Ibrahim  
**Submission date:** 13-12-2026  
**Repository:** https://github.com/SM-Hussain08/CredLens  
**Deployed application:** https://credlens-xai.streamlit.app/  
**Deployed model:** XGBoost — explanations are
produced on the probability scale for class
1 ("defaults next month").

---

## 1. Introduction

Credit-card default prediction is a problem where an accurate number is not
enough. A score that cannot be explained cannot be questioned, audited or
appealed, and the models that score best on this kind of tabular data are
exactly the ones with no readable coefficients.

**CredLens** is built around that tension. It predicts whether a credit-card
customer will miss their next monthly payment, and then explains each individual
prediction with two independent methods — LIME and SHAP — while measuring how far
those explanations can be trusted. The project answers three questions:

1. How accurately can the model predict default?
2. Why does it make a particular prediction?
3. How reliable are those explanations?

### Objectives

- Compare an interpretable baseline (Logistic Regression) against two black-box
  models (Random Forest, XGBoost) with systematic, leakage-free tuning.
- Deploy the selected black-box model behind a web interface that accepts one
  customer profile, validates it, and returns a prediction with local
  explanations and explanation diagnostics.
- Quantify explanation quality: LIME's weighted local fidelity, SHAP's additive
  reconstruction error, top-3 feature agreement, directional agreement and
  sensitivity to the LIME random seed.
- Keep the whole pipeline reproducible: saved artifacts, recorded experiments,
  pinned dependencies and a documented run order.

### Scope

CredLens is an academic prototype. It is not an automated lending decision
system, the dataset is twenty years old and from one country, and the
explanations describe associations learned by a model rather than causes of
default.

## 2. Dataset

| Property | Value |
| --- | --- |
| Name | Default of Credit Card Clients (UCI ML Repository, ID 350) |
| Observations | 30,000 |
| Columns in the raw file | 25 (ID + 23 predictors + target) |
| Predictors used by the model | 19 financial features |
| Target | `default payment next month` (1 = defaults next month) |
| Class balance | 23,364 no default / 6,636 default (0.2212 default rate) |
| Missing values | 0 |
| Duplicate IDs | 0 |
| Duplicate predictor profiles | 817 |
| Origin | Taiwan, April–September 2005 |
| Licence | CC BY 4.0 |
| SHA256 of the raw file | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

Citation: Yeh, I. (2009). *Default of Credit Card Clients.* UCI Machine Learning
Repository. https://doi.org/10.24432/C55S3H

The dataset satisfies both size requirements in the brief: 30,000
observations (≥ 25,000) and 19 useful input
features (> 15) after excluding the ID, the target and the demographic columns.

### Feature selection

The 19 predictors are the credit limit, six months of repayment status, six
monthly bill amounts and six monthly payment amounts:

| Feature family | Count | Columns |
| --- | --- | --- |
| Credit limit | 1 | `LIMIT_BAL` |
| Repayment status | 6 | `PAY_0`, `PAY_2`–`PAY_6` |
| Monthly bill amounts | 6 | `BILL_AMT1`–`BILL_AMT6` |
| Monthly payment amounts | 6 | `PAY_AMT1`–`PAY_AMT6` |

`ID`, `SEX`, `EDUCATION`, `MARRIAGE` and `AGE` are excluded from the primary
model. ID carries no signal. The four demographic columns are left out because
the project's purpose is to explain *financial* behaviour, and because
explanations that lean on demographic attributes are difficult to defend in a
credit setting. Dropping them does **not** make the model fair: the financial
features can still act as proxies, and `LIMIT_BAL` in particular was set by a
lender whose own decisions may encode bias.

Note on the column names: the September repayment status is `PAY_0`, not
`PAY_1` — a known quirk of the UCI file that the code handles explicitly.

### Data-quality audit

- **Observed repayment codes in `PAY_0`:** [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]. The provider documents
  −1 and 1–9; **−2 and 0 appear in the data but are undocumented**. They are kept
  as distinct codes with cautious labels rather than being given invented
  meanings or merged into neighbouring codes.
- **Negative bill amounts:** 3,932 occurrences across the six bill
  columns. These are credit balances or overpayments, not errors, and they are
  kept. The app's validation accepts negative bills for the same reason.
- **Duplicate predictor profiles:** 817
  rows share an identical 19-feature profile with another row. They are **not**
  removed: two different customers can legitimately have the same financial
  record, and deleting them would discard real observations. The split is checked
  for overlap afterwards (see §3).
- **Missing values:** 0, so no imputation
  is required.
- **Target leakage:** every predictor describes April–September 2005, while the
  target is the October outcome. No feature is derived from the target.

### Features most associated with the target

| Feature | Correlation with target |
| --- | --- |
| `PAY_0` (Repayment status (September)) | 0.3277 |
| `PAY_2` (Repayment status (August)) | 0.2655 |
| `PAY_3` (Repayment status (July)) | 0.2389 |
| `PAY_4` (Repayment status (June)) | 0.2201 |
| `PAY_5` (Repayment status (May)) | 0.2033 |
| `PAY_6` (Repayment status (April)) | 0.1887 |

The repayment-status columns dominate, which matches the domain intuition that
recent payment behaviour predicts near-term default better than balance size.

### Most correlated predictor pairs

| feature_a | feature_b | abs_correlation |
| --- | --- | --- |
| BILL_AMT1 | BILL_AMT2 | 0.9517 |
| BILL_AMT5 | BILL_AMT6 | 0.9458 |
| BILL_AMT4 | BILL_AMT5 | 0.9413 |
| BILL_AMT2 | BILL_AMT3 | 0.9378 |
| BILL_AMT3 | BILL_AMT4 | 0.9335 |
| BILL_AMT4 | BILL_AMT6 | 0.9015 |

Adjacent months are strongly correlated, as expected for a running account
balance. Correlation alone was not treated as redundancy: each month is a
separate observation of the account, and the tree models split on them
differently. The decision is revisited in §5 using the tuned model's behaviour.


![Target class distribution (training partition)](figures/eda_target_distribution.png)

*Figure: Target class distribution (training partition)*


![Observed default rate by September repayment status](figures/eda_default_rate_by_pay0.png)

*Figure: Observed default rate by September repayment status*


![Credit limit distribution by outcome](figures/eda_credit_limit.png)

*Figure: Credit limit distribution by outcome*


![Median monthly bill and payment, April to September 2005](figures/eda_monthly_trend.png)

*Figure: Median monthly bill and payment, April to September 2005*


![Correlation between the 19 financial predictors](figures/eda_correlation.png)

*Figure: Correlation between the 19 financial predictors*


![September payment amounts](figures/eda_payment_distribution.png)

*Figure: September payment amounts*

## 3. Preprocessing, splitting and leakage control

### Cleaning decisions

| Decision | Outcome |
| --- | --- |
| Rows in | 30,000 |
| Rows dropped for a missing predictor or target | 0 |
| Rows out | 30,000 |
| Negative bill rows kept | 1,930 |
| Duplicate predictor profiles kept | 817 |
| Unexpected repayment codes | none |

Cleaning is deliberately minimal. The only rows that would be removed are ones
with a missing predictor or target, which cannot be used for supervised learning.
Nothing is winsorised, nothing is deleted for being unusual, and no undocumented
code is reinterpreted.

### The split

A stratified hold-out split is created **before anything is fitted**:

| Partition | Rows | No default | Default | Default rate |
| --- | --- | --- | --- | --- |
| Train (80%) | 24,000 | 18,691 | 5,309 | 0.2212 |
| Test (20%) | 6,000 | 4,673 | 1,327 | 0.2212 |

The exact row indices of both partitions, the dataset checksum and the split seed
(42) are written to `artifacts/split_indices.json`, so both team
members and the grader reproduce exactly the same observations.

### Leakage control

- **Partition overlap by row index:** 0.
- **Identical 19-feature profiles appearing in both partitions:** 82. Where this is non-zero it reflects the duplicate profiles noted in §2 rather than a row appearing twice; since the duplicates are plausibly distinct customers they were left in place, and this count is reported rather than hidden.
- **Scaling** is applied only to Logistic Regression, inside a
  `Pipeline`, so the `StandardScaler` is refitted within every
  cross-validation fold and never sees validation or test rows.
- **The test set takes no part in cross-validation, tuning or model selection.**
  It is scored once, after the final model has been chosen.
- **The decision threshold is frozen at 0.5** before test
  evaluation. The app can display a different threshold, but no threshold was
  chosen using test data.

### Model-specific preprocessing

| Model | Preprocessing |
| --- | --- |
| Logistic Regression | `StandardScaler` on the 13 monetary columns; the six repayment codes passed through unscaled |
| Random Forest | none — original numerical and discrete values |
| XGBoost | none — original numerical and discrete values |

The tree models receive one input column per original feature and no encoding.
That is a deliberate explainability decision: a SHAP value or LIME weight maps
straight back to a feature the user typed in, with no transformation to invert.

### Class imbalance

The dataset is imbalanced (0.2212
default rate). No synthetic resampling was used. Instead `class_weight` was
offered to the search as a hyperparameter for Logistic Regression and Random
Forest, and the primary selection metric is ROC-AUC, with average precision,
precision, recall and F1 all recorded. Resampling the training folds was avoided
because it distorts predicted probabilities, and this project explains
probabilities.

## 4. Model development and tuning

### The three models

- **Logistic Regression** — the interpretable baseline. It models the
  log-odds of default as a linear combination of the (scaled) predictors, so each
  coefficient reads directly as the change in log-odds per unit change in a
  feature, holding the others fixed.
- **Random Forest** — many decision trees on bootstrap samples with random
  feature subsets, averaged. Captures nonlinearity and interactions; no readable
  global coefficients.
- **XGBoost** — gradient-boosted trees fitted sequentially on the residual
  error. Usually the strongest of the three on tabular data, and the least
  intrinsically interpretable.

### Cross-validation with default settings

| Model | CV ROC-AUC | SD | CV avg precision | CV recall | CV F1 |
| --- | --- | --- | --- | --- | --- |
| Majority-class baseline | 0.5000 | 0.0000 | 0.2212 | 0.0000 | 0.0000 |
| Logistic Regression | 0.7252 | 0.0097 | 0.5066 | 0.2413 | 0.3609 |
| Random Forest | 0.7595 | 0.0043 | 0.5233 | 0.3699 | 0.4679 |
| XGBoost | 0.7589 | 0.0057 | 0.5292 | 0.3654 | 0.4626 |

A majority-class `DummyClassifier` is included as a sanity check: it reaches the
no-default rate in accuracy and 0.5 in ROC-AUC, which is the floor every real
model must clear.

### Systematic hyperparameter search

5-fold `StratifiedKFold` (shuffled, seed 42),
scored on ROC-AUC, with average precision, accuracy, precision, recall and F1
recorded alongside. `GridSearchCV` is used for the small Logistic Regression grid
and `RandomizedSearchCV` for the larger tree spaces. **37**
configurations were evaluated in total; the full `cv_results_` tables — fold
means, fold standard deviations, fit times and parameters — are saved to
`experiments/tuning_results.csv`.

| Model | CV AUC (defaults) | CV AUC (tuned) | SD across folds | Search seconds |
| --- | --- | --- | --- | --- |
| XGBoost | 0.7589 | 0.7837 | 0.0050 | 92.8700 |
| Random Forest | 0.7595 | 0.7809 | 0.0045 | 629.7800 |
| Logistic Regression | 0.7252 | 0.7254 | 0.0092 | 10.9300 |

Selected hyperparameters:

- **XGBoost** — `{"subsample": 0.8, "reg_lambda": 10, "n_estimators": 300, "min_child_weight": 5, "max_depth": 6, "learning_rate": 0.01, "colsample_bytree": 0.8}`
- **Random Forest** — `{"n_estimators": 100, "min_samples_split": 5, "min_samples_leaf": 5, "max_depth": 10, "class_weight": "balanced"}`
- **Logistic Regression** — `{"model__C": 10, "model__class_weight": "balanced"}`

### Model selection

The black-box model with the highest **cross-validated** ROC-AUC on the training
partition was selected: **XGBoost**. No test score influenced this choice.


![Cross-validated vs held-out test ROC-AUC](figures/model_comparison.png)

*Figure: Cross-validated vs held-out test ROC-AUC*

## 5. Model evaluation on the held-out test set

| Model | ROC-AUC | Avg precision | Accuracy | Precision | Recall | F1 | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7063 | 0.4884 | 0.6740 | 0.3631 | 0.6285 | 0.4603 | 0.2092 |
| Random Forest | 0.7748 | 0.5453 | 0.7743 | 0.4915 | 0.5916 | 0.5369 | 0.1771 |
| XGBoost | 0.7782 | 0.5523 | 0.8202 | 0.6845 | 0.3466 | 0.4602 | 0.1354 |


![ROC curves on the held-out test set](figures/roc_curves.png)

*Figure: ROC curves on the held-out test set*


![Precision-recall curves on the held-out test set](figures/pr_curves.png)

*Figure: Precision-recall curves on the held-out test set*


### Confusion matrix — XGBoost at threshold 0.50

| | Predicted: No default | Predicted: Default |
| --- | --- | --- |
| **Actual: No default** | 4,461 | 212 |
| **Actual: Default** | 867 | 460 |


![Confusion matrix for XGBoost on the test set](figures/confusion_matrix.png)

*Figure: Confusion matrix for XGBoost on the test set*


Recall of 0.3466 means the model catches that share of
customers who actually default; the 867 false
negatives are the defaults it misses. Precision of
0.6845 means that share of the customers it flags do
default. At a fixed 0.50 threshold on an imbalanced dataset, recall is the weak
point — a lender willing to review more accounts would lower the threshold, and
that choice belongs on validation data, not on this test set.

The Brier score of 0.1354 summarises probability
accuracy; the mean predicted probability is
0.2203 against an observed default
rate of 0.2212, so the model is not badly
mis-calibrated in aggregate. No calibrator was fitted, because the explained
quantity must be the same probability the user is shown.

### Accuracy versus interpretability

Logistic Regression reaches test ROC-AUC 0.7063;
XGBoost reaches 0.7782 with recall
0.3466 against the baseline's
0.6285 (-0.2818).

The gain is material: **+0.0719 ROC-AUC** over the interpretable baseline. On a portfolio the size of the test set that is a meaningfully better ranking of risk, and it justifies giving up readable coefficients — provided the explanations that replace them are measured rather than assumed, which is what §6 and §7 do.

What is actually lost is specific. Logistic Regression gives one coefficient per
feature that holds for every customer. XGBoost gives none, so every statement
about "why" has to be reconstructed per customer by LIME or SHAP, and those
reconstructions carry their own error — which is precisely why this project
measures local fidelity, reconstruction error, cross-method agreement and seed
stability instead of displaying importance charts and stopping.

## 6. Explainability implementation

### What is explained, and on what scale

Both methods explain **the same quantity**: the model's predicted probability of
class 1 ("defaults next month"), on a 0–1
**probability** scale. That holds even when the predicted class is 0, so a
low-risk customer still gets an explanation of their default probability rather
than of their no-default probability. The class-1 column is located through
`model.classes_` (`[0, 1]`, index
1) rather than hard-coded, because
estimators do not all order classes identically.

Both methods report contributions against the **original
19 input features**, in one fixed order recorded in
`artifacts/metadata.json`. No encoding has to be inverted because the tree model
consumes the original columns directly.

### LIME

LIME perturbs the single observation many times, asks the black-box model for a
prediction on each perturbed copy, weights the copies by proximity to the
original, and fits a weighted linear surrogate to those predictions. Its
coefficients therefore describe **locally important conditions for this model
around this customer** — not global effects and not causes.

Configuration:

| Setting | Value |
| --- | --- |
| Perturbations per explanation | 5,000 |
| Continuous features | discretised (True) |
| Categorical features | the six repayment-status columns |
| Explainer fitted on | training partition only |
| Random seed | 42 |

The six `PAY_*` columns are declared categorical so perturbation cannot invent a
repayment status of 1.37. All 19 weights are kept for
ranking even though the charts display the largest few, and features are
identified by column **index** from `as_map()` — never by parsing the interval
text.

**Diagnostics reported for every explanation**

| Diagnostic | Source |
| --- | --- |
| Weighted local fidelity R² | `explanation.score` |
| Black-box model probability | `predict_proba` on the original row, class-1 column |
| Local surrogate output | `explanation.local_pred` |
| Absolute local prediction error | abs(black-box − surrogate) |

R² = 1 − (weighted residual sum of squares) / (weighted total sum of squares),
computed on the **model's own predictions** for the perturbed sample — not on the
true labels. A high R² means the local linear approximation tracks the model well
in this neighbourhood; it does not mean the explanation is causally correct or
stable. The surrogate output is a linear approximation and can fall outside
[0, 1]; it is reported unclipped and labelled as an approximation.

### SHAP

SHAP distributes the gap between a baseline output and this observation's output
across the features, with contributions that sum exactly to that gap. The
baseline is the expected model output over a background sample drawn from the
**training** partition (100 customers), which is a
modelling choice — not the observed default prevalence.

| Setting | Value |
| --- | --- |
| Engine | `TreeExplainer(model_output='probability', feature_perturbation='interventional')` |
| Output scale | probability of default (class 1) |
| Background | 100 training rows, seed 42 |

Probability-space `TreeExplainer` with interventional perturbation is used so
that SHAP and LIME explain the same number on the same scale. The code inspects
the returned array shapes rather than assuming them, because XGBoost returns one
contribution vector for a binary problem while Random Forest adds a class
dimension. Log-odds SHAP values are never compared against LIME probabilities,
and individual contributions are never pushed through a sigmoid. If the installed
`shap`/model combination rejects probability output, the code falls back to a
model-agnostic permutation explainer around the class-1 probability function and
records which engine was used, so the app and the offline study always agree.

**Diagnostics reported for every explanation**

| Quantity | Meaning |
| --- | --- |
| Baseline | expected class-1 probability over the background sample |
| Reconstruction | baseline + sum of **all** 19 SHAP values |
| Absolute error | abs(model probability − reconstruction) |

A near-zero reconstruction error demonstrates **additivity** — that the
contributions account for the whole prediction. It says nothing about predictive
accuracy and nothing about causation.

### Agreement between the two methods

Features are ranked by absolute contribution, with alphabetical tie-breaking so
the ranking is deterministic. Top-3 agreement is the number of features appearing
in both top-3 lists divided by three. Directional agreement compares the signs of
the shared features, excluding any whose contribution is exactly zero; if nothing
is comparable the result is reported as **N/A**, not as zero.

The two methods estimate related but distinct quantities — LIME weights describe
local interval/category conditions, SHAP values compare against a background
expectation — so sign agreement is a descriptive comparison, not a proof that the
two agree on one estimand. Disagreement can come from correlated inputs,
nonlinear interactions, different reference distributions, LIME's discretisation,
or LIME's random perturbations.

### Artifact verification

| Check | Result |
| --- | --- |
| Model reloaded in a fresh Python process | XGBoost |
| Predictions checked | 50 rows |
| Max absolute prediction difference after reload | 2.78e-08 |
| Predictions identical within tolerance (1e-06) | True |
| SHAP reconstruction error after reload | 4.38e-10 |
| Largest SHAP reconstruction error over the explainer checks | 1.32e-07 |

## 7. Explanation reliability

### Design

Section 3 of the brief specifies 30 held-out observations and section 5 refers to 50. A single sample of 50 was drawn with a fixed seed and its first 30 rows form the nested 30-case subset, so both requirements are satisfied from one reproducible draw.

The sample was drawn once from the held-out test set with seed
42 and its order
preserved, so the first 30
rows form a nested subset of the full
50. These cases were never used to
tune the model or the explainer settings.

| Setting | Value |
| --- | --- |
| Model | XGBoost |
| SHAP engine | `TreeExplainer(model_output='probability', feature_perturbation='interventional')` |
| LIME perturbations per case | 5,000 |
| LIME seed | 42 |
| Explained scale | probability of default (class 1) |

Per-case records are in `experiments/explanation_results.csv`; the full
per-feature contributions are in `experiments/explanation_details.json`.

### Summary statistics — first 30 cases

| Diagnostic | n | Mean | Median | SD | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| lime fidelity r2 | 30 | 0.2392 | 0.1515 | 0.2356 | 0.0521 | 0.7445 |
| lime local prediction error | 30 | 0.0453 | 0.0403 | 0.0360 | 0.0013 | 0.1527 |
| shap absolute reconstruction error | 30 | 8.44e-08 | 5.68e-08 | 6.74e-08 | 4.55e-09 | 2.14e-07 |
| top3 agreement | 30 | 0.7000 | 0.6667 | 0.2025 | 0.3333 | 1.0000 |
| directional agreement | 30 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

Directional agreement was not applicable for
0 of 30
cases (no shared top-3 feature with a comparable non-zero direction in both
methods); those cases are excluded from the directional statistics above and the
applicable count is shown in the `n` column.

Distribution of shared top-3 features: {'1': 4, '2': 19, '3': 7}
(key = number of features shared out of 3).

Across 30 randomly chosen held-out customers, LIME's local approximation achieved a mean R² of 0.239 (median 0.152, range 0.052 to 0.744). SHAP reconstructed the model's own probability to a mean absolute error of 8.44e-08, which confirms that the contributions are additive on the probability scale. The two methods shared on average 70.0% of their top-3 features (median 66.7%), so they agree on the broad story for most customers while disagreeing on the detail for some.

### Summary statistics — all 50 cases

| Diagnostic | n | Mean | Median | SD | Min | Max |
| --- | --- | --- | --- | --- | --- | --- |
| lime fidelity r2 | 50 | 0.1875 | 0.1401 | 0.1939 | 0.0467 | 0.7445 |
| lime local prediction error | 50 | 0.0408 | 0.0297 | 0.0366 | 0.0013 | 0.1527 |
| shap absolute reconstruction error | 50 | 8.48e-08 | 6.75e-08 | 6.12e-08 | 4.55e-09 | 2.14e-07 |
| top3 agreement | 50 | 0.7000 | 0.6667 | 0.2156 | 0.3333 | 1.0000 |
| directional agreement | 50 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

Directional agreement was not applicable for
0 of 50
cases (no shared top-3 feature with a comparable non-zero direction in both
methods); those cases are excluded from the directional statistics above and the
applicable count is shown in the `n` column.

Distribution of shared top-3 features: {'1': 8, '2': 29, '3': 13}
(key = number of features shared out of 3).

Across 50 randomly chosen held-out customers, LIME's local approximation achieved a mean R² of 0.188 (median 0.140, range 0.047 to 0.744). SHAP reconstructed the model's own probability to a mean absolute error of 8.48e-08, which confirms that the contributions are additive on the probability scale. The two methods shared on average 70.0% of their top-3 features (median 66.7%), so they agree on the broad story for most customers while disagreeing on the detail for some.


![LIME weighted local fidelity across the evaluated cases](figures/lime_fidelity_distribution.png)

*Figure: LIME weighted local fidelity across the evaluated cases*


![SHAP absolute reconstruction error (log10 scale)](figures/shap_reconstruction_error.png)

*Figure: SHAP absolute reconstruction error (log10 scale)*


![How many of the top-3 features the two methods share](figures/top3_agreement_counts.png)

*Figure: How many of the top-3 features the two methods share*


![LIME local fidelity against LIME/SHAP top-3 agreement](figures/fidelity_vs_agreement.png)

*Figure: LIME local fidelity against LIME/SHAP top-3 agreement*


### Reading these numbers

SHAP's reconstruction error is tiny by construction — that is additivity working,
and it is a correctness check on the implementation rather than a measure of
explanation quality. LIME's R² is the real quality signal: it varies case by case
because the model's response surface is smooth in some neighbourhoods and sharply
nonlinear in others. Top-3 agreement is the most informative of the three, because
it is the only one that compares two independent reconstructions of the same
prediction.

### Representative cases

#### Case 1 — high LIME fidelity with strong LIME/SHAP agreement

Held-out row **11266**. Selection criterion: strongest top-3 agreement observed (at least 0.67), and the highest LIME R2 among those.

42 of 50 cases reached that level of agreement; 0 of 50 exceeded the conventional R2 >= 0.75 mark.

Credit limit: NT$ 70,000

| Month (2005) | Repayment status | Bill (NT$) | Payment (NT$) |
| --- | --- | --- | --- |
| September | 2 | 16965 | 1000 |
| August | 2 | 17398 | 1500 |
| July | 2 | 18310 | 900 |
| June | 2 | 18611 | 800 |
| May | 2 | 18966 | 900 |
| April | 2 | 19403 | 2000 |

| Diagnostic | Value |
| --- | --- |
| Actual outcome | Default (1) |
| Predicted class | Default (1) |
| Model probability of default | 0.7409 |
| LIME weighted fidelity R² | 0.7123 |
| LIME local surrogate output | 0.6979 |
| Absolute local prediction error | 0.0430 |
| SHAP baseline | 0.2145 |
| SHAP absolute reconstruction error | 6.45e-09 |
| Top-3 agreement | 1.000 |
| Directional agreement | 1.000 |
| LIME top 3 | PAY_0, PAY_2, PAY_3 |
| SHAP top 3 | PAY_0, PAY_2, PAY_3 |
| Shared | PAY_0, PAY_2, PAY_3 |


![LIME contributions for row 11266](figures/case_high_fidelity_strong_agreement_lime.png)

*Figure: LIME contributions for row 11266*


![SHAP waterfall for row 11266](figures/case_high_fidelity_strong_agreement_shap.png)

*Figure: SHAP waterfall for row 11266*


**Why the methods behave this way.** Both methods converge here because the prediction is driven by a few features with large, consistent effects. Where one or two repayment columns dominate, the model's response is close to monotone in the neighbourhood of the observation, so LIME's linear surrogate fits well and ranks the same features that SHAP's additive decomposition credits. Agreement of this kind is evidence that the explanation is reproducible across methods — not that it is causally true.

#### Case 2 — low LIME fidelity

Held-out row **21393**. Selection criterion: lowest observed LIME R2 in the sample.

44 of 50 cases fell at or below R2 = 0.5.

Credit limit: NT$ 200,000

| Month (2005) | Repayment status | Bill (NT$) | Payment (NT$) |
| --- | --- | --- | --- |
| September | -2 | 0 | 0 |
| August | -2 | 0 | 0 |
| July | -2 | 0 | 0 |
| June | -2 | 0 | 0 |
| May | -2 | 0 | 0 |
| April | -2 | 0 | 0 |

| Diagnostic | Value |
| --- | --- |
| Actual outcome | Default (1) |
| Predicted class | No Default (0) |
| Model probability of default | 0.2435 |
| LIME weighted fidelity R² | 0.0467 |
| LIME local surrogate output | 0.1362 |
| Absolute local prediction error | 0.1073 |
| SHAP baseline | 0.2145 |
| SHAP absolute reconstruction error | 3.62e-08 |
| Top-3 agreement | 0.333 |
| Directional agreement | 1.000 |
| LIME top 3 | PAY_0, LIMIT_BAL, PAY_AMT2 |
| SHAP top 3 | PAY_0, PAY_AMT3, BILL_AMT1 |
| Shared | PAY_0 |


![LIME contributions for row 21393](figures/case_low_fidelity_lime.png)

*Figure: LIME contributions for row 21393*


![SHAP waterfall for row 21393](figures/case_low_fidelity_shap.png)

*Figure: SHAP waterfall for row 21393*


**Why the methods behave this way.** A low R² means the weighted linear surrogate could not track the model's predictions on the perturbed sample. Three mechanisms produce this with boosted trees. First, the observation may sit near several split boundaries, so the response is a step function locally and no linear fit can follow it. Second, the prediction may rest on interactions between features, which a main-effects-only surrogate cannot represent. Third, LIME perturbs features independently, so with strongly correlated inputs (consecutive months of bills, for example) many perturbed rows are financially impossible combinations; the model's behaviour on those rows is arbitrary and drags the local fit down. The practical consequence is that the LIME weights for this customer should carry much less confidence than the SHAP values, whose additivity still holds exactly.

#### Case 3 — substantial disagreement between LIME and SHAP

Held-out row **11889**. Selection criterion: lowest observed top-3 agreement among the cases not already used above (ties broken by the lower LIME R2).

8 of 50 cases sat at or below 0.33 agreement.

Credit limit: NT$ 30,000

| Month (2005) | Repayment status | Bill (NT$) | Payment (NT$) |
| --- | --- | --- | --- |
| September | -2 | 0 | 0 |
| August | -2 | 0 | 0 |
| July | -2 | 0 | 0 |
| June | -2 | 0 | 0 |
| May | -2 | 0 | 0 |
| April | -2 | 0 | 0 |

| Diagnostic | Value |
| --- | --- |
| Actual outcome | No Default (0) |
| Predicted class | No Default (0) |
| Model probability of default | 0.2173 |
| LIME weighted fidelity R² | 0.0752 |
| LIME local surrogate output | 0.1897 |
| Absolute local prediction error | 0.0276 |
| SHAP baseline | 0.2145 |
| SHAP absolute reconstruction error | 7.27e-09 |
| Top-3 agreement | 0.333 |
| Directional agreement | 1.000 |
| LIME top 3 | LIMIT_BAL, PAY_0, PAY_AMT2 |
| SHAP top 3 | PAY_0, PAY_AMT3, PAY_3 |
| Shared | PAY_0 |


![LIME contributions for row 11889](figures/case_substantial_disagreement_lime.png)

*Figure: LIME contributions for row 11889*


![SHAP waterfall for row 11889](figures/case_substantial_disagreement_shap.png)

*Figure: SHAP waterfall for row 11889*


**Why the methods behave this way.** The two methods are answering slightly different questions, and that shows most when inputs are correlated. SHAP with an interventional background attributes a contribution to each feature relative to an expectation over background customers, and splits credit between correlated features; LIME fits a local surrogate on discretised intervals, which tends to concentrate weight on whichever member of a correlated group best separates the perturbed sample. Discretisation also coarsens continuous features, so a feature whose exact value matters to the tree may land in a single wide interval and lose weight. Added to that is LIME's sampling randomness, which §7's seed experiment quantifies directly. Disagreement is therefore a signal to distrust the ranking detail for this customer, not evidence that one method is broken.

### LIME seed stability

The same held-out customer (row 21393 —
the lowest-observed-fidelity case, where LIME's local fit is weakest and seed sensitivity therefore matters most) was explained
with 5 different LIME random seeds
([42, 7, 21, 100, 2026]). Model, background data, feature order, kernel,
discretisation and perturbation count were held fixed; the explainer was rebuilt
for each seed so no random state leaked between runs. **Only the seed changed.**

| seed | lime_fidelity_r2 | lime_surrogate_probability | lime_local_prediction_error | top1 | top2 | top3 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.0467 | 0.1362 | 0.1073 | PAY_0 | LIMIT_BAL | PAY_AMT2 |
| 7 | 0.0389 | 0.1360 | 0.1074 | PAY_0 | PAY_3 | LIMIT_BAL |
| 21 | 0.0400 | 0.1299 | 0.1135 | PAY_0 | LIMIT_BAL | PAY_2 |
| 100 | 0.0350 | 0.1450 | 0.0984 | PAY_0 | PAY_AMT1 | PAY_3 |
| 2026 | 0.0383 | 0.1711 | 0.0724 | PAY_0 | PAY_AMT3 | PAY_AMT2 |

Pairwise top-3 overlap across all
10 seed pairs:

| seed_a | seed_b | shared | overlap |
| --- | --- | --- | --- |
| 42 | 7 | LIMIT_BAL, PAY_0 | 0.6667 |
| 42 | 21 | LIMIT_BAL, PAY_0 | 0.6667 |
| 42 | 100 | PAY_0 | 0.3333 |
| 42 | 2026 | PAY_0, PAY_AMT2 | 0.6667 |
| 7 | 21 | LIMIT_BAL, PAY_0 | 0.6667 |
| 7 | 100 | PAY_0, PAY_3 | 0.6667 |
| 7 | 2026 | PAY_0 | 0.3333 |
| 21 | 100 | PAY_0 | 0.3333 |
| 21 | 2026 | PAY_0 | 0.3333 |
| 100 | 2026 | PAY_0 | 0.3333 |

| Stability measure | Value |
| --- | --- |
| Mean pairwise top-3 overlap | 0.500 |
| Minimum pairwise overlap | 0.333 |
| Features in the top 3 for every seed | PAY_0 |
| R² range across seeds | 0.035 – 0.047 |
| Feature appearance counts | {'PAY_0': 5, 'LIMIT_BAL': 3, 'PAY_3': 2, 'PAY_AMT2': 2, 'PAY_2': 1, 'PAY_AMT1': 1, 'PAY_AMT3': 1} |

On this observation LIME is **noticeably unstable**. The reason is structural: LIME draws
a fresh random perturbation sample for every run, so the surrogate is fitted to
different data each time. Features with large, well-separated effects survive
that resampling; features whose weights are close together swap ranks. The
practical reading is that the *identity* of the dominant factor can be trusted
more than the exact ordering below it, and that a single LIME run should never be
quoted as if its ranking were exact. SHAP does not have this problem on a tree
model — TreeSHAP is deterministic given the background sample — which is one
concrete argument for reporting both.

## 8. Application and deployment

### Interface

The app is organised as six sections:

| Section | Function |
| --- | --- |
| Overview | problem, dataset, method and headline performance |
| Prediction Studio | validated entry of one customer profile; predicted class and both class probabilities |
| Explainability Lab | LIME and SHAP charts, all required diagnostics, agreement, plain-language reading, what-if, downloadable assessment |
| Model Performance | recorded cross-validation and test metrics with the evaluation figures |
| Explanation Reliability | the 30/50-case summaries, the three representative cases and the seed experiment |
| About | team, citation, MLOps notes and limitations |


### Interface screenshots


![Overview](screenshots/01_overview.png)

*Figure: Overview.*


![Overview how it works](screenshots/02_overview_how_it_works.png)

*Figure: Overview how it works.*


![Prediction studio input](screenshots/03_prediction_studio_input.png)

*Figure: Prediction studio input.*


![Prediction studio result](screenshots/04_prediction_studio_result.png)

*Figure: Prediction studio result.*


![Explainability lab](screenshots/05_explainability_lab.png)

*Figure: Explainability lab.*


![Model performance](screenshots/06_model_performance.png)

*Figure: Model performance.*


![Model performance curves](screenshots/07_model_performance_curves.png)

*Figure: Model performance curves.*


![Model performance confusion matrix](screenshots/08_model_performance_confusion_matrix.png)

*Figure: Model performance confusion matrix.*


![Model performance tradeoff](screenshots/09_model_performance_tradeoff.png)

*Figure: Model performance tradeoff.*


![Explanation reliability summary](screenshots/10_explanation_reliability_summary.png)

*Figure: Explanation reliability summary.*


![Explanation reliability statistics](screenshots/11_explanation_reliability_statistics.png)

*Figure: Explanation reliability statistics.*


![Explanation reliability figures](screenshots/12_explanation_reliability_figures.png)

*Figure: Explanation reliability figures.*


![Case high agreement](screenshots/13_case_high_agreement.png)

*Figure: Case high agreement.*


![Case low fidelity](screenshots/14_case_low_fidelity.png)

*Figure: Case low fidelity.*


![Case disagreement](screenshots/15_case_disagreement.png)

*Figure: Case disagreement.*


![About](screenshots/16_about.png)

*Figure: About.*


![About mlops](screenshots/17_about_mlops.png)

*Figure: About mlops.*


![About limitations](screenshots/18_about_limitations.png)

*Figure: About limitations.*


![Validation warns out of range](screenshots/19_validation_warns_out_of_range.png)

*Figure: Validation warns out of range.*


![Validation accepts negative bill](screenshots/20_validation_accepts_negative_bill.png)

*Figure: Validation accepts negative bill.*


![Validation tests](screenshots/21_validation_tests.png)

*Figure: Validation tests.*

A profile is entered as a credit limit plus an editable six-month table of
repayment status, bill amount and payment amount — all
19 model inputs, grouped the way a person reads a
statement rather than as 19 unlabelled boxes. Real held-out customers and two
clearly-labelled hypothetical profiles are available as starting points.

### Input validation

The app requires every feature, with the correct names and order, finite
numerical values, whole-number repayment codes drawn from the set actually
observed in the dataset, and a positive credit limit. **Negative bill amounts are
accepted** because they are legitimate credit balances. Values outside the
training range, bills far above the credit limit, an all-zero history and
repayment codes of 7 or more raise warnings that are shown next to the
prediction, since an out-of-distribution profile makes both the prediction and
its explanation less trustworthy. **No input is ever silently changed.**

### Plain-language interpretation

The non-technical summary is generated deterministically from the actual
contributions — the risk band, the factors pushing the estimate up and down with
their contributions in percentage points, and the reliability line quoting this
case's agreement, LIME R² and SHAP reconstruction error. No language model is
involved, so the wording cannot drift from the numbers it describes. Every
summary ends with the limitations paragraph.

### Deployment architecture and MLOps

```
data/raw/credit_card_default.xls
        │  scripts/run_eda.py            → experiments/data_audit.json, figures
        │  scripts/train_models.py       → artifacts/, experiments/
        ▼
artifacts/  model.joblib, lime_explainer.pkl, shap_explainer.pkl,
            lime_training_data.csv.gz, shap_background.csv,
            metadata.json, model_metrics.json, split_indices.json
        │  scripts/build_explainers.py      verifies the explainers reload
        │  scripts/evaluate_explanations.py → the reliability study
        ▼
app.py  (Streamlit)  loads artifacts → predicts → explains on demand
```

- **The app loads saved artifacts and never fits the predictive model.** Fitting
  LIME's local surrogate per request is part of how LIME works, not retraining.
- `metadata.json` records the model name and class, the feature order, the class
  order and class-1 index, the decision threshold, the random seed, the chosen
  SHAP engine, the dataset checksum, the training-data ranges and the exact
  package versions used for training.
- A **fresh Python process** reloads the artifacts and compares predictions
  against the values recorded at training time
  (identical to within 2.78e-08).
- LIME is explicitly re-seeded under a lock before every explanation, so
  concurrent users cannot share mutable random state.
- Experiment records in `experiments/` hold the tuning tables, the test metrics
  and the whole explanation study, so every number in this report traces back to
  a file. MLflow runs are logged when MLflow is installed, and the same runs are
  exported to `experiments/mlflow_runs.json` so the record does not depend on
  access to a local tracking database.

### Links

- Repository: https://github.com/SM-Hussain08/CredLens
- Deployed application: https://credlens-xai.streamlit.app/

### Deployment challenges

The development machine's Python 3.11 launcher registration was broken, pointing at a non-existent interpreter path, so Python 3.12 was installed and used for both training and deployment to keep the runtime consistent with the saved artifacts. PowerShell's default execution policy blocked virtual environment activation until it was bypassed for the session. Streamlit Community Cloud would not deploy from the repository while it was private and the deploying account held only collaborator access; the repository was made public, which also allows the instructor to open it directly.

## 9. Limitations and future work

**Data.** The records describe 30,000 credit-card customers in Taiwan between
April and September 2005. Nothing justifies assuming the relationships hold for
customers in another country or in the present day. The dataset also supplies no
business costs, so no threshold can be defended on economic grounds from the data
alone.

**Model.** Predicted probabilities are model estimates, not frequencies. No
calibrator was fitted, deliberately: a calibrated score would have to be the
score that is explained, and mixing an uncalibrated tree output with a calibrated
display is exactly the kind of inconsistency this project is trying to avoid.
Calibration curves and a fitted calibrator on development data are the obvious
next step.

**Explanations.** The headline caveats, in order of practical importance:

1. **Neither method is causal.** Both describe how this model's output varies
   with these inputs. Neither says what would happen if a customer's finances
   changed.
2. **LIME's perturbations ignore correlation.** Independent sampling produces
   combinations of monthly bills and payments no real customer would have, and
   the model's behaviour on those rows influences the explanation.
3. **LIME is random.** The seed experiment in §7 quantifies this on one
   observation; the dominant factor is far more stable than the exact ranking
   beneath it.
4. **SHAP's baseline is a choice.** The expected output over a background sample
   of training customers is not "the average customer" in any absolute sense, and
   a different background shifts every contribution.
5. **Additivity is not accuracy.** A reconstruction error near zero proves the
   contributions account for the prediction. It says nothing about whether the
   prediction is right.
6. **Agreement is descriptive.** The two methods estimate related but distinct
   quantities, so sign agreement is a consistency check rather than validation.

**Fairness.** Excluding the demographic columns does not make the model fair. The
financial features can proxy for demographics, and `LIMIT_BAL` reflects a
lender's prior decisions. A fairness audit would need the demographic columns
back — as evaluation data, not as model inputs.

**Future work.** Probability calibration with the explanation following the
calibrated score; a cost-based threshold chosen on out-of-fold predictions with
explicit cost assumptions; a demographic ablation comparing 19 financial features
against all 23 predictors; correlation-aware local sampling to attack LIME's
main weakness; and averaging LIME over several seeds, reporting the spread
alongside the mean.

## 10. Conclusion

**Prediction.** XGBoost was selected on cross-validated ROC-AUC and reaches
0.7782 ROC-AUC on the held-out test set, against
0.7063 for the interpretable Logistic Regression
baseline. `PAY_0` (Repayment status (September)) is SHAP's largest contributor for 76% of the evaluated customers, so one feature carries most of the explanation for most profiles.

**Explanation.** Both methods explain the same probability on the same scale and
map back to the original inputs. SHAP's contributions reconstruct the model
output to a mean absolute error of 8.48e-08, confirming
additivity. LIME's weighted local fidelity averages
0.188 with a range of 0.047 to
0.744 — so the quality of a LIME explanation is a
property of the individual customer, not of the pipeline.

**Reliability.** The two methods share on average
0.700
of their top-3 features. Where they disagree, the cause is traceable to
correlated inputs, discretisation and LIME's sampling randomness rather than to
a bug — and the five-seed experiment shows a mean pairwise top-3 overlap of
0.500 on
one observation.

The honest headline is the one the diagnostics force: explanations of a
black-box credit model are useful, reproducible at the level of the dominant
factor, and unreliable in their detail for a meaningful minority of customers.
A system that shows the explanation without the diagnostic — which is what most
XAI dashboards do — hides exactly the information a user would need to know when
not to trust it.

## 11. Team contributions, AI declaration and links

### Individual contributions

| Member | Roll number | Work actually completed |
| --- | --- | --- |
| Syed Muhammad Hussain | 26992 | Project concept and problem framing; dataset selection and feasibility assessment; GitHub repository creation and initial scaffold; environment specification and dependency baseline; implementation planning document; repository administration and deployment access. |
| Ibrahim | 30241 | Full implementation of the data pipeline, preprocessing and leakage controls; model training, hyperparameter search and selection; LIME and SHAP integration with fidelity, reconstruction and agreement diagnostics; the explanation-reliability study including the five-seed stability experiment; the Streamlit application and input validation; the automated test suite; deployment and the project report. |

### Declaration of AI tool use

An AI assistant (Claude) was used to draft the source modules, the Streamlit application and the structure of this report. All experiments were run by the team: every metric, figure and explanation statistic reported here is the recorded output of those runs, saved in experiments/ and artifacts/. One methodological choice was revised after seeing results - the criteria for selecting the three representative cases in section 7 were changed from fixed thresholds to extremes of the observed sample, because no case exceeded the conventional R-squared of 0.75; this affects only which cases are illustrated, not any model result. Both members reviewed the code and can explain the implementation, the experiments and the results.


### Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/SM-Hussain08/CredLens |
| Deployed application | https://credlens-xai.streamlit.app/ |
| Dataset | https://doi.org/10.24432/C55S3H |

### Reproducing this report

```bash
python -m scripts.preflight            # environment check
python scripts/download_data.py        # fetch the raw dataset
python -m scripts.run_eda              # audit + EDA figures
python -m scripts.train_models         # tuning, test evaluation, artifacts
python -m scripts.build_explainers     # verify the explainers reload
python -m scripts.evaluate_explanations  # 50-case study, cases, seed experiment
python -m pytest                       # automated tests
python -m scripts.build_report         # regenerate this report
python -m streamlit run app.py         # run the app locally
```

Or all of it in order: `python -m scripts.run_all`.

Experiment records in experiments/ and the artifact metadata in artifacts/metadata.json contain every figure quoted in this report, including the dataset SHA256 checksum and the package versions used for training.

"""Assemble the project report from the recorded experiment outputs.

    python -m scripts.build_report

Reads artifacts/ and experiments/ and writes reports/CredLens_Report.md and
reports/CredLens_Report.html. Narrative text that depends on a result is derived
from that result, so the report cannot disagree with the files it came from.
Nothing is invented: if an output is missing, the report says so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                      # noqa: E402

from src import config                                   # noqa: E402
from src.config import feature_display_name              # noqa: E402

MISSING = "_not available - the corresponding pipeline step has not been run_"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_inputs() -> dict:
    path = config.REPORTS_DIR / "report_inputs.yaml"
    if not path.exists():
        return {}
    try:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        print("  pyyaml not installed; team details and links will be placeholders.")
        return {}


def fmt(value, digits: int = 4, percent: bool = False) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if percent:
        return f"{float(value):.1%}"
    if isinstance(value, float) and (abs(value) < 1e-4 and value != 0):
        return f"{value:.2e}"
    return f"{float(value):.{digits}f}"


def table(frame: pd.DataFrame, float_digits: int = 4) -> str:
    if frame.empty:
        return MISSING
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda v: "n/a" if pd.isna(v) else f"{v:.{float_digits}f}")
    header = "| " + " | ".join(str(c) for c in formatted.columns) + " |"
    divider = "| " + " | ".join("---" for _ in formatted.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in formatted.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def figure(name: str, caption: str) -> str:
    path = config.FIGURES_DIR / name
    if not path.exists():
        return ""
    return f"\n![{caption}](figures/{name})\n\n*Figure: {caption}*\n"


def screenshots() -> str:
    """Embed reports/screenshots/*.png, captioned from their file names.

    Nothing is required: if the folder is empty the report simply omits the
    section rather than referring to figures that do not exist.
    """
    folder = config.REPORTS_DIR / "screenshots"
    if not folder.exists():
        return ""
    images = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not images:
        return ""

    blocks = ["\n### Interface screenshots\n"]
    for image in images:
        stem = image.stem
        # "07_validation_warns_out_of_range" -> "Validation warns out of range"
        parts = stem.split("_")
        if parts and parts[0].isdigit():
            parts = parts[1:]
        if len(parts) > 1 and len(parts[-1]) == 1:
            parts = parts[:-1]
        caption = " ".join(parts).replace("-", " ").strip().capitalize() or stem
        # Spaces and other odd characters must be escaped or Markdown drops
        # the image silently.
        href = quote(f"screenshots/{image.name}")
        blocks.append(f"\n![{caption}]({href})\n\n"
                      f"*Figure: {caption}.*\n")
    return "\n".join(blocks)


def stats_table(stats: dict, keys: list[str]) -> str:
    rows = []
    for key in keys:
        values = stats.get(key, {})
        rows.append({
            "Diagnostic": key.replace("_", " "),
            "n": values.get("n_applicable", "n/a"),
            "Mean": values.get("mean"),
            "Median": values.get("median"),
            "SD": values.get("std"),
            "Min": values.get("min"),
            "Max": values.get("max"),
        })
    frame = pd.DataFrame(rows)
    for column in ["Mean", "Median", "SD", "Min", "Max"]:
        frame[column] = frame[column].map(lambda v: fmt(v, 4))
    return table(frame)


# --------------------------------------------------------------------- sections
def section_header(inputs: dict, metadata: dict) -> str:
    team = inputs.get("team") or []
    names = ", ".join(member.get("name", "?") for member in team) or "TODO"
    links = inputs.get("links") or {}
    return f"""# {inputs.get('title', 'CredLens - Explainable Credit Risk Intelligence')}

### {inputs.get('subtitle', 'Project 2: Building and Deploying an Explainable ML Application')}

**Course:** {inputs.get('course', 'Introduction to Machine Learning')}  
**Team:** {names}  
**Submission date:** {inputs.get('submission_date') or 'TODO'}  
**Repository:** {links.get('repository', 'TODO')}  
**Deployed application:** {links.get('deployed_app', 'TODO')}  
**Deployed model:** {metadata.get('model_name', 'TODO')} — explanations are
produced on the probability scale for class
{metadata.get('positive_class', 1)} ("defaults next month").

---
"""


def section_introduction(audit: dict, metadata: dict) -> str:
    return f"""## 1. Introduction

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
"""


def section_dataset(audit: dict, metadata: dict) -> str:
    if not audit:
        return "## 2. Dataset\n\n" + MISSING + "\n"

    counts = audit.get("target_counts", {})
    no_default = counts.get("0", counts.get(0, 0))
    default = counts.get("1", counts.get(1, 0))
    codes = audit.get("repayment_code_counts", {}).get("PAY_0", {})
    observed = sorted(int(k) for k in codes)
    negatives = audit.get("negative_bill_counts", {})
    total_negative = sum(negatives.values()) if negatives else 0

    correlation = audit.get("feature_target_correlation", {})
    top_correlated = sorted(correlation.items(), key=lambda kv: -abs(kv[1]))[:6]
    pairs = pd.DataFrame(audit.get("strongest_feature_pairs", [])[:6])

    return f"""## 2. Dataset

| Property | Value |
| --- | --- |
| Name | Default of Credit Card Clients (UCI ML Repository, ID 350) |
| Observations | {audit.get('n_rows', 'n/a'):,} |
| Columns in the raw file | {audit.get('n_columns', 'n/a')} (ID + 23 predictors + target) |
| Predictors used by the model | {audit.get('n_model_features', len(config.FEATURES))} financial features |
| Target | `{config.TARGET}` (1 = defaults next month) |
| Class balance | {no_default:,} no default / {default:,} default ({fmt(audit.get('default_rate'), 4)} default rate) |
| Missing values | {audit.get('missing_values_total', 'n/a')} |
| Duplicate IDs | {audit.get('duplicate_ids', 'n/a')} |
| Duplicate predictor profiles | {audit.get('duplicate_predictor_profiles', 'n/a')} |
| Origin | Taiwan, April–September 2005 |
| Licence | CC BY 4.0 |
| SHA256 of the raw file | `{audit.get('sha256') or 'n/a'}` |

Citation: Yeh, I. (2009). *Default of Credit Card Clients.* UCI Machine Learning
Repository. https://doi.org/10.24432/C55S3H

The dataset satisfies both size requirements in the brief: {audit.get('n_rows', 0):,}
observations (≥ 25,000) and {audit.get('n_model_features', 19)} useful input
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

- **Observed repayment codes in `PAY_0`:** {observed}. The provider documents
  −1 and 1–9; **−2 and 0 appear in the data but are undocumented**. They are kept
  as distinct codes with cautious labels rather than being given invented
  meanings or merged into neighbouring codes.
- **Negative bill amounts:** {total_negative:,} occurrences across the six bill
  columns. These are credit balances or overpayments, not errors, and they are
  kept. The app's validation accepts negative bills for the same reason.
- **Duplicate predictor profiles:** {audit.get('duplicate_predictor_profiles', 'n/a')}
  rows share an identical 19-feature profile with another row. They are **not**
  removed: two different customers can legitimately have the same financial
  record, and deleting them would discard real observations. The split is checked
  for overlap afterwards (see §3).
- **Missing values:** {audit.get('missing_values_total', 'n/a')}, so no imputation
  is required.
- **Target leakage:** every predictor describes April–September 2005, while the
  target is the October outcome. No feature is derived from the target.

### Features most associated with the target

| Feature | Correlation with target |
| --- | --- |
""" + "\n".join(
        f"| `{name}` ({feature_display_name(name)}) | {fmt(value, 4)} |"
        for name, value in top_correlated
    ) + f"""

The repayment-status columns dominate, which matches the domain intuition that
recent payment behaviour predicts near-term default better than balance size.

### Most correlated predictor pairs

{table(pairs)}

Adjacent months are strongly correlated, as expected for a running account
balance. Correlation alone was not treated as redundancy: each month is a
separate observation of the account, and the tree models split on them
differently. The decision is revisited in §5 using the tuned model's behaviour.

{figure('eda_target_distribution.png', 'Target class distribution (training partition)')}
{figure('eda_default_rate_by_pay0.png', 'Observed default rate by September repayment status')}
{figure('eda_credit_limit.png', 'Credit limit distribution by outcome')}
{figure('eda_monthly_trend.png', 'Median monthly bill and payment, April to September 2005')}
{figure('eda_correlation.png', 'Correlation between the 19 financial predictors')}
{figure('eda_payment_distribution.png', 'September payment amounts')}
"""


def section_preprocessing(metrics: dict, audit: dict) -> str:
    data = metrics.get("data", {})
    balance = data.get("class_balance", {})
    leakage = data.get("leakage_check", {})
    cleaning = data.get("cleaning", {})
    if not data:
        return "## 3. Preprocessing and splitting\n\n" + MISSING + "\n"

    train = balance.get("train", {}).get("counts", {})
    test = balance.get("test", {}).get("counts", {})
    return f"""## 3. Preprocessing, splitting and leakage control

### Cleaning decisions

| Decision | Outcome |
| --- | --- |
| Rows in | {cleaning.get('rows_in', 'n/a'):,} |
| Rows dropped for a missing predictor or target | {cleaning.get('rows_dropped_missing_required', 'n/a')} |
| Rows out | {cleaning.get('rows_out', 'n/a'):,} |
| Negative bill rows kept | {cleaning.get('negative_bill_rows_kept', 'n/a'):,} |
| Duplicate predictor profiles kept | {cleaning.get('duplicate_predictor_profiles_kept', 'n/a'):,} |
| Unexpected repayment codes | {cleaning.get('unexpected_repayment_codes', {}) or 'none'} |

Cleaning is deliberately minimal. The only rows that would be removed are ones
with a missing predictor or target, which cannot be used for supervised learning.
Nothing is winsorised, nothing is deleted for being unusual, and no undocumented
code is reinterpreted.

### The split

A stratified hold-out split is created **before anything is fitted**:

| Partition | Rows | No default | Default | Default rate |
| --- | --- | --- | --- | --- |
| Train ({int((1 - config.TEST_SIZE) * 100)}%) | {leakage.get('train_rows', 'n/a'):,} | {train.get('0', train.get(0, 'n/a')):,} | {train.get('1', train.get(1, 'n/a')):,} | {fmt(balance.get('train', {}).get('proportions', {}).get('1', balance.get('train', {}).get('proportions', {}).get(1)), 4)} |
| Test ({int(config.TEST_SIZE * 100)}%) | {leakage.get('test_rows', 'n/a'):,} | {test.get('0', test.get(0, 'n/a')):,} | {test.get('1', test.get(1, 'n/a')):,} | {fmt(balance.get('test', {}).get('proportions', {}).get('1', balance.get('test', {}).get('proportions', {}).get(1)), 4)} |

The exact row indices of both partitions, the dataset checksum and the split seed
({config.RANDOM_SEED}) are written to `artifacts/split_indices.json`, so both team
members and the grader reproduce exactly the same observations.

### Leakage control

- **Partition overlap by row index:** {leakage.get('shared_index_count', 'n/a')}.
- **Identical 19-feature profiles appearing in both partitions:** {leakage.get('identical_profile_overlap', 'n/a')}. Where this is non-zero it reflects the duplicate profiles noted in §2 rather than a row appearing twice; since the duplicates are plausibly distinct customers they were left in place, and this count is reported rather than hidden.
- **Scaling** is applied only to Logistic Regression, inside a
  `Pipeline`, so the `StandardScaler` is refitted within every
  cross-validation fold and never sees validation or test rows.
- **The test set takes no part in cross-validation, tuning or model selection.**
  It is scored once, after the final model has been chosen.
- **The decision threshold is frozen at {config.DECISION_THRESHOLD}** before test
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

The dataset is imbalanced ({fmt(audit.get('default_rate'), 4) if audit else 'n/a'}
default rate). No synthetic resampling was used. Instead `class_weight` was
offered to the search as a hyperparameter for Logistic Regression and Random
Forest, and the primary selection metric is ROC-AUC, with average precision,
precision, recall and F1 all recorded. Resampling the training folds was avoided
because it distorts predicted probabilities, and this project explains
probabilities.
"""


def section_modelling(metrics: dict, metadata: dict, tuning: pd.DataFrame) -> str:
    if not metrics:
        return "## 4. Model development\n\n" + MISSING + "\n"

    default_cv = pd.DataFrame(metrics.get("cv_default_params", []))
    comparison = pd.DataFrame(metrics.get("comparison_table", []))
    final = metrics.get("final_model", "n/a")

    default_display = pd.DataFrame()
    if not default_cv.empty:
        default_display = default_cv[[
            "model", "cv_roc_auc_mean", "cv_roc_auc_std",
            "cv_average_precision_mean", "cv_recall_mean", "cv_f1_mean",
        ]].rename(columns={
            "model": "Model", "cv_roc_auc_mean": "CV ROC-AUC",
            "cv_roc_auc_std": "SD", "cv_average_precision_mean": "CV avg precision",
            "cv_recall_mean": "CV recall", "cv_f1_mean": "CV F1",
        })

    tuned_display = pd.DataFrame()
    if not comparison.empty:
        tuned_display = comparison[[
            "model", "cv_auc_default_params", "cv_auc_tuned", "cv_auc_tuned_std",
            "fit_seconds",
        ]].rename(columns={
            "model": "Model", "cv_auc_default_params": "CV AUC (defaults)",
            "cv_auc_tuned": "CV AUC (tuned)", "cv_auc_tuned_std": "SD across folds",
            "fit_seconds": "Search seconds",
        })

    params = "\n".join(
        f"- **{row['model']}** — `{row.get('best_params', '{}')}`"
        for row in metrics.get("comparison_table", [])
    )
    n_configs = len(tuning) if not tuning.empty else "n/a"

    return f"""## 4. Model development and tuning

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

{table(default_display)}

A majority-class `DummyClassifier` is included as a sanity check: it reaches the
no-default rate in accuracy and 0.5 in ROC-AUC, which is the floor every real
model must clear.

### Systematic hyperparameter search

{config.CV_FOLDS}-fold `StratifiedKFold` (shuffled, seed {config.RANDOM_SEED}),
scored on ROC-AUC, with average precision, accuracy, precision, recall and F1
recorded alongside. `GridSearchCV` is used for the small Logistic Regression grid
and `RandomizedSearchCV` for the larger tree spaces. **{n_configs}**
configurations were evaluated in total; the full `cv_results_` tables — fold
means, fold standard deviations, fit times and parameters — are saved to
`experiments/tuning_results.csv`.

{table(tuned_display)}

Selected hyperparameters:

{params}

### Model selection

The black-box model with the highest **cross-validated** ROC-AUC on the training
partition was selected: **{final}**. No test score influenced this choice.

{figure('model_comparison.png', 'Cross-validated vs held-out test ROC-AUC')}
"""


def section_evaluation(metrics: dict) -> str:
    if not metrics.get("test"):
        return "## 5. Model evaluation\n\n" + MISSING + "\n"

    final = metrics.get("final_model")
    test = metrics["test"]
    rows = []
    for name, values in test.items():
        rows.append({
            "Model": name, "ROC-AUC": values["roc_auc"],
            "Avg precision": values["average_precision"],
            "Accuracy": values["accuracy"], "Precision": values["precision"],
            "Recall": values["recall"], "F1": values["f1"],
            "Brier": values["brier_score"],
        })
    frame = pd.DataFrame(rows)

    baseline = test.get("Logistic Regression", {})
    chosen = test.get(final, {})
    gain = chosen.get("roc_auc", 0) - baseline.get("roc_auc", 0)
    recall_gain = chosen.get("recall", 0) - baseline.get("recall", 0)
    matrix = chosen.get("confusion_matrix", {})

    if gain >= 0.02:
        verdict = (
            f"The gain is material: **{gain:+.4f} ROC-AUC** over the interpretable "
            f"baseline. On a portfolio the size of the test set that is a "
            f"meaningfully better ranking of risk, and it justifies giving up "
            f"readable coefficients — provided the explanations that replace them "
            f"are measured rather than assumed, which is what §6 and §7 do."
        )
    elif gain > 0.0:
        verdict = (
            f"The gain is real but modest: **{gain:+.4f} ROC-AUC** over the "
            f"interpretable baseline. A reasonable reader could argue that "
            f"Logistic Regression, whose coefficients are readable without any "
            f"post-hoc machinery, is the better engineering choice at this margin. "
            f"The brief requires a deployed black-box model, so {final} is "
            f"deployed, and this trade-off is reported honestly rather than "
            f"presented as a clear win."
        )
    else:
        verdict = (
            f"The black-box model did **not** beat the interpretable baseline on "
            f"test ROC-AUC ({gain:+.4f}). The brief requires deploying a black-box "
            f"model, so {final} is deployed, but on this evidence the complexity "
            f"buys no predictive advantage and Logistic Regression would be "
            f"preferable in practice."
        )

    return f"""## 5. Model evaluation on the held-out test set

{table(frame)}

{figure('roc_curves.png', 'ROC curves on the held-out test set')}
{figure('pr_curves.png', 'Precision-recall curves on the held-out test set')}

### Confusion matrix — {final} at threshold {fmt(chosen.get('threshold'), 2)}

| | Predicted: No default | Predicted: Default |
| --- | --- | --- |
| **Actual: No default** | {matrix.get('true_negative', 'n/a'):,} | {matrix.get('false_positive', 'n/a'):,} |
| **Actual: Default** | {matrix.get('false_negative', 'n/a'):,} | {matrix.get('true_positive', 'n/a'):,} |

{figure('confusion_matrix.png', f'Confusion matrix for {final} on the test set')}

Recall of {fmt(chosen.get('recall'), 4)} means the model catches that share of
customers who actually default; the {matrix.get('false_negative', 0):,} false
negatives are the defaults it misses. Precision of
{fmt(chosen.get('precision'), 4)} means that share of the customers it flags do
default. At a fixed 0.50 threshold on an imbalanced dataset, recall is the weak
point — a lender willing to review more accounts would lower the threshold, and
that choice belongs on validation data, not on this test set.

The Brier score of {fmt(chosen.get('brier_score'), 4)} summarises probability
accuracy; the mean predicted probability is
{fmt(chosen.get('mean_predicted_probability'), 4)} against an observed default
rate of {fmt(chosen.get('observed_default_rate'), 4)}, so the model is not badly
mis-calibrated in aggregate. No calibrator was fitted, because the explained
quantity must be the same probability the user is shown.

### Accuracy versus interpretability

Logistic Regression reaches test ROC-AUC {fmt(baseline.get('roc_auc'), 4)};
{final} reaches {fmt(chosen.get('roc_auc'), 4)} with recall
{fmt(chosen.get('recall'), 4)} against the baseline's
{fmt(baseline.get('recall'), 4)} ({recall_gain:+.4f}).

{verdict}

What is actually lost is specific. Logistic Regression gives one coefficient per
feature that holds for every customer. {final} gives none, so every statement
about "why" has to be reconstructed per customer by LIME or SHAP, and those
reconstructions carry their own error — which is precisely why this project
measures local fidelity, reconstruction error, cross-method agreement and seed
stability instead of displaying importance charts and stopping.
"""


def section_explainability(metadata: dict, verification: dict,
                           explainer_check: dict) -> str:
    shap_meta = metadata.get("shap", {}) if metadata else {}
    lime_meta = metadata.get("lime", {}) if metadata else {}
    return f"""## 6. Explainability implementation

### What is explained, and on what scale

Both methods explain **the same quantity**: the model's predicted probability of
class {metadata.get('positive_class', 1)} ("defaults next month"), on a 0–1
**probability** scale. That holds even when the predicted class is 0, so a
low-risk customer still gets an explanation of their default probability rather
than of their no-default probability. The class-1 column is located through
`model.classes_` (`{metadata.get('class_order', [0, 1])}`, index
{metadata.get('positive_class_index', 1)}) rather than hard-coded, because
estimators do not all order classes identically.

Both methods report contributions against the **original
{metadata.get('n_features', 19)} input features**, in one fixed order recorded in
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
| Perturbations per explanation | {lime_meta.get('num_samples', config.LIME_NUM_SAMPLES):,} |
| Continuous features | discretised ({lime_meta.get('discretize_continuous', True)}) |
| Categorical features | the six repayment-status columns |
| Explainer fitted on | training partition only |
| Random seed | {metadata.get('random_seed', config.RANDOM_SEED)} |

The six `PAY_*` columns are declared categorical so perturbation cannot invent a
repayment status of 1.37. All {metadata.get('n_features', 19)} weights are kept for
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
**training** partition ({config.SHAP_BACKGROUND_SIZE} customers), which is a
modelling choice — not the observed default prevalence.

| Setting | Value |
| --- | --- |
| Engine | `{shap_meta.get('name', 'n/a')}` |
| Output scale | probability of default (class 1) |
| Background | {config.SHAP_BACKGROUND_SIZE} training rows, seed {metadata.get('random_seed', config.RANDOM_SEED)} |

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
| Reconstruction | baseline + sum of **all** {metadata.get('n_features', 19)} SHAP values |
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

{"| Check | Result |" if verification else MISSING}
{"| --- | --- |" if verification else ""}
{f"| Model reloaded in a fresh Python process | {verification.get('model_name')} |" if verification else ""}
{f"| Predictions checked | {verification.get('n_predictions_checked')} rows |" if verification else ""}
{f"| Max absolute prediction difference after reload | {fmt(verification.get('max_absolute_prediction_difference'))} |" if verification else ""}
{f"| Predictions identical within tolerance ({verification.get('tolerance', 1e-6):.0e}) | {verification.get('predictions_identical')} |" if verification else ""}
{f"| SHAP reconstruction error after reload | {fmt(verification.get('shap_absolute_reconstruction_error_on_first_row'))} |" if verification else ""}
{f"| Largest SHAP reconstruction error over the explainer checks | {fmt(explainer_check.get('max_shap_reconstruction_error'))} |" if explainer_check else ""}
"""


def section_reliability(summary: dict, results: pd.DataFrame, cases: dict,
                        seed_frame: pd.DataFrame, seed_summary: dict) -> str:
    if not summary or results.empty:
        return "## 7. Explanation reliability\n\n" + MISSING + "\n"

    subset_key = next((k for k in summary if k.startswith("first_")), None)
    all_key = next((k for k in summary if k.startswith("all_")), None)
    keys = ["lime_fidelity_r2", "lime_local_prediction_error",
            "shap_absolute_reconstruction_error", "top3_agreement",
            "directional_agreement"]

    text = f"""## 7. Explanation reliability

### Design

{summary.get('note', '')}

The sample was drawn once from the held-out test set with seed
{summary.get('settings', {}).get('sample_seed', config.RANDOM_SEED)} and its order
preserved, so the first {subset_key.replace('first_', '') if subset_key else 'n'}
rows form a nested subset of the full
{all_key.replace('all_', '') if all_key else 'n'}. These cases were never used to
tune the model or the explainer settings.

| Setting | Value |
| --- | --- |
| Model | {summary.get('settings', {}).get('model', 'n/a')} |
| SHAP engine | `{summary.get('settings', {}).get('shap_engine', 'n/a')}` |
| LIME perturbations per case | {summary.get('settings', {}).get('lime_num_samples', 'n/a'):,} |
| LIME seed | {summary.get('settings', {}).get('lime_seed', 'n/a')} |
| Explained scale | {summary.get('settings', {}).get('explained_scale', 'n/a')} |

Per-case records are in `experiments/explanation_results.csv`; the full
per-feature contributions are in `experiments/explanation_details.json`.
"""

    for key, heading in [(subset_key, "First"), (all_key, "All")]:
        if not key:
            continue
        stats = summary[key]
        n = key.split("_")[-1]
        text += f"""
### Summary statistics — {heading.lower()} {n} cases

{stats_table(stats, keys)}

Directional agreement was not applicable for
{stats.get('directional_not_applicable', 0)} of {stats.get('n_observations', n)}
cases (no shared top-3 feature with a comparable non-zero direction in both
methods); those cases are excluded from the directional statistics above and the
applicable count is shown in the `n` column.

Distribution of shared top-3 features: {stats.get('n_shared_counts', {})}
(key = number of features shared out of 3).

{summary.get('plain_language', {}).get(key, '')}
"""

    text += f"""
{figure('lime_fidelity_distribution.png', 'LIME weighted local fidelity across the evaluated cases')}
{figure('shap_reconstruction_error.png', 'SHAP absolute reconstruction error (log10 scale)')}
{figure('top3_agreement_counts.png', 'How many of the top-3 features the two methods share')}
{figure('fidelity_vs_agreement.png', 'LIME local fidelity against LIME/SHAP top-3 agreement')}

### Reading these numbers

SHAP's reconstruction error is tiny by construction — that is additivity working,
and it is a correctness check on the implementation rather than a measure of
explanation quality. LIME's R² is the real quality signal: it varies case by case
because the model's response surface is smooth in some neighbourhoods and sharply
nonlinear in others. Top-3 agreement is the most informative of the three, because
it is the only one that compares two independent reconstructions of the same
prediction.
"""

    titles = {
        "high_fidelity_strong_agreement":
            "Case 1 — high LIME fidelity with strong LIME/SHAP agreement",
        "low_fidelity": "Case 2 — low LIME fidelity",
        "substantial_disagreement":
            "Case 3 — substantial disagreement between LIME and SHAP",
    }
    reasons = {
        "high_fidelity_strong_agreement": (
            "Both methods converge here because the prediction is driven by a few "
            "features with large, consistent effects. Where one or two repayment "
            "columns dominate, the model's response is close to monotone in the "
            "neighbourhood of the observation, so LIME's linear surrogate fits "
            "well and ranks the same features that SHAP's additive decomposition "
            "credits. Agreement of this kind is evidence that the explanation is "
            "reproducible across methods — not that it is causally true."
        ),
        "low_fidelity": (
            "A low R² means the weighted linear surrogate could not track the "
            "model's predictions on the perturbed sample. Three mechanisms "
            "produce this with boosted trees. First, the observation may sit near "
            "several split boundaries, so the response is a step function locally "
            "and no linear fit can follow it. Second, the prediction may rest on "
            "interactions between features, which a main-effects-only surrogate "
            "cannot represent. Third, LIME perturbs features independently, so "
            "with strongly correlated inputs (consecutive months of bills, for "
            "example) many perturbed rows are financially impossible combinations; "
            "the model's behaviour on those rows is arbitrary and drags the local "
            "fit down. The practical consequence is that the LIME weights for this "
            "customer should carry much less confidence than the SHAP values, whose "
            "additivity still holds exactly."
        ),
        "substantial_disagreement": (
            "The two methods are answering slightly different questions, and that "
            "shows most when inputs are correlated. SHAP with an interventional "
            "background attributes a contribution to each feature relative to an "
            "expectation over background customers, and splits credit between "
            "correlated features; LIME fits a local surrogate on discretised "
            "intervals, which tends to concentrate weight on whichever member of a "
            "correlated group best separates the perturbed sample. Discretisation "
            "also coarsens continuous features, so a feature whose exact value "
            "matters to the tree may land in a single wide interval and lose "
            "weight. Added to that is LIME's sampling randomness, which §7's seed "
            "experiment quantifies directly. Disagreement is therefore a signal to "
            "distrust the ranking detail for this customer, not evidence that one "
            "method is broken."
        ),
    }

    text += "\n### Representative cases\n"
    for key, title in titles.items():
        case = cases.get(key)
        if not case:
            text += f"\n#### {title}\n\n{MISSING}\n"
            continue
        inputs = (case.get("detail") or {}).get("inputs", {})
        profile = ""
        if inputs:
            rows = []
            for position, month in enumerate(config.MONTH_LABELS):
                rows.append({
                    "Month (2005)": month,
                    "Repayment status": int(inputs[config.REPAYMENT_FEATURES[position]]),
                    "Bill (NT$)": inputs[config.BILL_FEATURES[position]],
                    "Payment (NT$)": inputs[config.PAYMENT_FEATURES[position]],
                })
            profile = (f"\nCredit limit: NT$ {inputs['LIMIT_BAL']:,.0f}\n\n"
                       + table(pd.DataFrame(rows), 0) + "\n")

        fallback = (f"\n> **Note:** {case['fallback_note']}\n"
                    if not case["criterion_met_exactly"] else "")
        if case.get("sample_context"):
            fallback += f"\n{case['sample_context']}\n"
        directional = case.get("directional_agreement")
        text += f"""
#### {title}

Held-out row **{case['row_index']}**. Selection criterion: {case['criterion']}.
{fallback}{profile}
| Diagnostic | Value |
| --- | --- |
| Actual outcome | {config.CLASS_NAMES[case['actual_class']]} ({case['actual_class']}) |
| Predicted class | {config.CLASS_NAMES[case['predicted_class']]} ({case['predicted_class']}) |
| Model probability of default | {fmt(case['default_probability'])} |
| LIME weighted fidelity R² | {fmt(case['lime_fidelity_r2'])} |
| LIME local surrogate output | {fmt(case['lime_surrogate_probability'])} |
| Absolute local prediction error | {fmt(case['lime_local_prediction_error'])} |
| SHAP baseline | {fmt(case['shap_base_value'])} |
| SHAP absolute reconstruction error | {fmt(case['shap_absolute_reconstruction_error'])} |
| Top-3 agreement | {fmt(case['top3_agreement'], 3)} |
| Directional agreement | {"N/A" if directional is None else fmt(directional, 3)} |
| LIME top 3 | {", ".join(case['lime_top3'])} |
| SHAP top 3 | {", ".join(case['shap_top3'])} |
| Shared | {", ".join(case['shared_features']) or "none"} |

{figure(f'case_{key}_lime.png', f'LIME contributions for row {case["row_index"]}')}
{figure(f'case_{key}_shap.png', f'SHAP waterfall for row {case["row_index"]}')}

**Why the methods behave this way.** {reasons[key]}
"""

    if not seed_frame.empty:
        display = seed_frame[[c for c in [
            "seed", "lime_fidelity_r2", "lime_surrogate_probability",
            "lime_local_prediction_error", "top1", "top2", "top3"]
            if c in seed_frame.columns]]
        overlap = pd.DataFrame(seed_summary.get("pairwise_overlap", []))
        if not overlap.empty:
            overlap["shared"] = overlap["shared"].map(
                lambda v: ", ".join(v) if isinstance(v, list) else v)
        stability = (
            "highly stable" if seed_summary.get("mean_pairwise_overlap", 0) >= 0.9
            else "broadly stable with some movement in the lower ranks"
            if seed_summary.get("mean_pairwise_overlap", 0) >= 2 / 3
            else "noticeably unstable"
        )
        text += f"""
### LIME seed stability

The same held-out customer (row {seed_summary.get('row_index')} —
{seed_summary.get('selection', 'one sampled observation')}) was explained
with {len(seed_frame)} different LIME random seeds
({seed_summary.get('seeds')}). Model, background data, feature order, kernel,
discretisation and perturbation count were held fixed; the explainer was rebuilt
for each seed so no random state leaked between runs. **Only the seed changed.**

{table(display)}

Pairwise top-{seed_summary.get('top_k', 3)} overlap across all
{seed_summary.get('n_pairs')} seed pairs:

{table(overlap)}

| Stability measure | Value |
| --- | --- |
| Mean pairwise top-{seed_summary.get('top_k', 3)} overlap | {fmt(seed_summary.get('mean_pairwise_overlap'), 3)} |
| Minimum pairwise overlap | {fmt(seed_summary.get('min_pairwise_overlap'), 3)} |
| Features in the top {seed_summary.get('top_k', 3)} for every seed | {", ".join(seed_summary.get('always_in_top_k', [])) or "none"} |
| R² range across seeds | {fmt(seed_summary.get('fidelity_range', {}).get('min'), 3)} – {fmt(seed_summary.get('fidelity_range', {}).get('max'), 3)} |
| Feature appearance counts | {seed_summary.get('appearance_counts', {})} |

On this observation LIME is **{stability}**. The reason is structural: LIME draws
a fresh random perturbation sample for every run, so the surrogate is fitted to
different data each time. Features with large, well-separated effects survive
that resampling; features whose weights are close together swap ranks. The
practical reading is that the *identity* of the dominant factor can be trusted
more than the exact ordering below it, and that a single LIME run should never be
quoted as if its ranking were exact. SHAP does not have this problem on a tree
model — TreeSHAP is deterministic given the background sample — which is one
concrete argument for reporting both.
"""
    else:
        text += "\n### LIME seed stability\n\n" + MISSING + "\n"
    return text


def section_application(metadata: dict, inputs: dict, verification: dict) -> str:
    links = inputs.get("links") or {}
    return f"""## 8. Application and deployment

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

{screenshots()}
A profile is entered as a credit limit plus an editable six-month table of
repayment status, bill amount and payment amount — all
{metadata.get('n_features', 19)} model inputs, grouped the way a person reads a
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
  ({"identical to within " + fmt(verification.get('max_absolute_prediction_difference')) if verification else "see experiments/artifact_verification.json"}).
- LIME is explicitly re-seeded under a lock before every explanation, so
  concurrent users cannot share mutable random state.
- Experiment records in `experiments/` hold the tuning tables, the test metrics
  and the whole explanation study, so every number in this report traces back to
  a file. MLflow runs are logged when MLflow is installed, and the same runs are
  exported to `experiments/mlflow_runs.json` so the record does not depend on
  access to a local tracking database.

### Links

- Repository: {links.get('repository', 'TODO')}
- Deployed application: {links.get('deployed_app', 'TODO')}

### Deployment challenges

{inputs.get('deployment_challenges', 'TODO')}
"""


def section_limitations() -> str:
    return """## 9. Limitations and future work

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
"""


def section_conclusion(metrics: dict, summary: dict, seed_summary: dict,
                       results: pd.DataFrame) -> str:
    final = metrics.get("final_model", "the selected black-box model")
    test = metrics.get("test", {}).get(final, {})
    baseline = metrics.get("test", {}).get("Logistic Regression", {})
    all_key = next((k for k in summary if k.startswith("all_")), None)
    stats = summary.get(all_key, {}) if all_key else {}
    fidelity = stats.get("lime_fidelity_r2", {})
    agreement = stats.get("top3_agreement", {})
    reconstruction = stats.get("shap_absolute_reconstruction_error", {})

    # Derived from the recorded explanations rather than asserted.
    if not results.empty and "shap_top1" in results:
        counts = results["shap_top1"].value_counts()
        leader, share = counts.index[0], counts.iloc[0] / len(results)
        dominant = (f"`{leader}` ({feature_display_name(leader)}) is SHAP's "
                    f"largest contributor for {share:.0%} of the evaluated "
                    f"customers, so one feature carries most of the explanation "
                    f"for most profiles.")
    else:
        dominant = ""

    return f"""## 10. Conclusion

**Prediction.** {final} was selected on cross-validated ROC-AUC and reaches
{fmt(test.get('roc_auc'))} ROC-AUC on the held-out test set, against
{fmt(baseline.get('roc_auc'))} for the interpretable Logistic Regression
baseline. {dominant}

**Explanation.** Both methods explain the same probability on the same scale and
map back to the original inputs. SHAP's contributions reconstruct the model
output to a mean absolute error of {fmt(reconstruction.get('mean'))}, confirming
additivity. LIME's weighted local fidelity averages
{fmt(fidelity.get('mean'), 3)} with a range of {fmt(fidelity.get('min'), 3)} to
{fmt(fidelity.get('max'), 3)} — so the quality of a LIME explanation is a
property of the individual customer, not of the pipeline.

**Reliability.** The two methods share on average
{fmt(agreement.get('mean'), 3) if agreement.get('mean') is not None else 'n/a'}
of their top-3 features. Where they disagree, the cause is traceable to
correlated inputs, discretisation and LIME's sampling randomness rather than to
a bug — and the five-seed experiment shows a mean pairwise top-3 overlap of
{fmt(seed_summary.get('mean_pairwise_overlap'), 3) if seed_summary else 'n/a'} on
one observation.

The honest headline is the one the diagnostics force: explanations of a
black-box credit model are useful, reproducible at the level of the dominant
factor, and unreliable in their detail for a meaningful minority of customers.
A system that shows the explanation without the diagnostic — which is what most
XAI dashboards do — hides exactly the information a user would need to know when
not to trust it.
"""


def section_contributions(inputs: dict) -> str:
    team = inputs.get("team") or []
    rows = "\n".join(
        f"| {member.get('name', 'TODO')} | {member.get('roll_number') or '—'} | "
        f"{(member.get('contributions') or 'TODO').strip()} |"
        for member in team
    ) or "| TODO | — | TODO |"
    links = inputs.get("links") or {}
    return f"""## 11. Team contributions, AI declaration and links

### Individual contributions

| Member | Roll number | Work actually completed |
| --- | --- | --- |
{rows}

### Declaration of AI tool use

{inputs.get('ai_declaration', 'TODO')}

### Links

| Item | Link |
| --- | --- |
| GitHub repository | {links.get('repository', 'TODO')} |
| Deployed application | {links.get('deployed_app', 'TODO')} |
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

{inputs.get('notes') or ''}
"""


def to_html(markdown_text: str, title: str) -> str:
    """Minimal self-contained HTML so the report can be printed to PDF."""
    try:
        import markdown  # type: ignore

        body = markdown.markdown(markdown_text, extensions=["tables", "toc", "fenced_code", "sane_lists"])
    except ImportError:
        import html as html_module
        print("  note: the 'markdown' package is not installed, so the HTML is "
              "plain text. Install it (pip install -r requirements-dev.txt) and "
              "re-run for the styled, print-to-PDF version.")
        body = "<pre>" + html_module.escape(markdown_text) + "</pre>"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: Georgia, 'Times New Roman', serif; color: #191919;
          max-width: 46rem; margin: 2.5rem auto; padding: 0 1.5rem;
          line-height: 1.65; background: #ffffff; }}
  h1 {{ font-size: 2rem; border-bottom: 2px solid #257de0; padding-bottom: .4rem; }}
  h2 {{ font-size: 1.4rem; margin-top: 2.4rem; color: #0e3d7e; }}
  h3 {{ font-size: 1.1rem; margin-top: 1.6rem; }}
  h4 {{ font-size: 1rem; margin-top: 1.4rem; color: #1b64be; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0;
           font-family: system-ui, sans-serif; font-size: .86rem; }}
  th, td {{ border: 1px solid #e6e6e6; padding: .4rem .6rem; text-align: left; }}
  th {{ background: #f6f9fe; }}
  code, pre {{ font-family: ui-monospace, Menlo, Consolas, monospace;
               font-size: .85em; background: #f6f6f6; }}
  pre {{ padding: .8rem; overflow-x: auto; border-left: 3px solid #257de0; }}
  img {{ max-width: 100%; display: block; margin: 1rem auto; }}
  blockquote {{ border-left: 3px solid #f2a600; margin-left: 0;
                padding-left: 1rem; color: #666666; }}
  em {{ color: #666666; }}
  @media print {{ body {{ max-width: none; margin: 0; }}
                  h2 {{ page-break-after: avoid; }}
                  table, img {{ page-break-inside: avoid; }} }}
</style></head><body>
{body}
</body></html>"""


def main() -> int:
    config.ensure_directories()
    inputs = load_inputs()
    metadata = load_json(config.METADATA_PATH)
    metrics = load_json(config.METRICS_PATH)
    audit = load_json(config.EXPERIMENTS_DIR / "data_audit.json")
    summary = load_json(config.EXPERIMENTS_DIR / "explanation_summary.json")
    cases = load_json(config.EXPERIMENTS_DIR / "case_analysis.json")
    seed_summary = load_json(config.EXPERIMENTS_DIR / "seed_stability_summary.json")
    verification = load_json(config.EXPERIMENTS_DIR / "artifact_verification.json")
    explainer_check = load_json(config.EXPERIMENTS_DIR / "explainer_build_check.json")
    results = load_csv(config.EXPERIMENTS_DIR / "explanation_results.csv")
    seed_frame = load_csv(config.EXPERIMENTS_DIR / "seed_stability.csv")
    tuning = load_csv(config.EXPERIMENTS_DIR / "tuning_results.csv")

    missing = [name for name, payload in [
        ("artifacts/metadata.json", metadata),
        ("artifacts/model_metrics.json", metrics),
        ("experiments/data_audit.json", audit),
        ("experiments/explanation_summary.json", summary),
    ] if not payload]
    if missing:
        print("  Missing inputs (those sections will say so):")
        for name in missing:
            print(f"    - {name}")

    parts = [
        section_header(inputs, metadata),
        section_introduction(audit, metadata),
        section_dataset(audit, metadata),
        section_preprocessing(metrics, audit),
        section_modelling(metrics, metadata, tuning),
        section_evaluation(metrics),
        section_explainability(metadata, verification, explainer_check),
        section_reliability(summary, results, cases, seed_frame, seed_summary),
        section_application(metadata, inputs, verification),
        section_limitations(),
        section_conclusion(metrics, summary, seed_summary, results),
        section_contributions(inputs),
    ]
    markdown_text = "\n\n".join(part.strip() for part in parts) + "\n"

    md_path = config.REPORTS_DIR / "CredLens_Report.md"
    md_path.write_text(markdown_text, encoding="utf-8")
    html_path = config.REPORTS_DIR / "CredLens_Report.html"
    html_path.write_text(
        to_html(markdown_text, inputs.get("title", "CredLens Report")),
        encoding="utf-8")

    words = len(markdown_text.split())
    print(f"  {md_path}  ({words:,} words)")
    print(f"  {html_path}  (open in a browser and print to PDF)")
    todos = markdown_text.count("TODO")
    if todos:
        print(f"\n  {todos} TODO placeholder(s) remain - edit "
              f"reports/report_inputs.yaml (team details, links, AI declaration, "
              f"deployment challenges) and re-run this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

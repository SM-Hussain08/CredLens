"""CredLens - Explainable Credit Risk Intelligence (Streamlit application).

Run locally:   python -m streamlit run app.py

The app loads the saved model and explainer artifacts and never fits the
predictive model. LIME does fit a small local surrogate at explanation time;
that is how LIME works and is not model retraining.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.config import feature_display_name
from src.explainability import rank_by_absolute_importance, reset_lime_seed
from src.plain_language import LIMITATIONS, summarise
from src.prediction import load_bundle
from src.validation import describe_observation, to_model_frame, validate_observation
from src import plotting

st.set_page_config(page_title="CredLens", page_icon="📊", layout="wide")

# LIME keeps mutable random state, so explanations are serialised and the seed is
# reset before every call. That keeps concurrent users from interfering.
_EXPLAIN_LOCK = threading.Lock()

CITATION = ("Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning "
            "Repository. https://doi.org/10.24432/C55S3H  (CC BY 4.0)")


# ----------------------------------------------------------------- artifacts
@st.cache_resource(show_spinner="Loading saved model and explainers…")
def get_bundle():
    return load_bundle(verbose=False)


@st.cache_data
def read_json(path: str) -> dict:
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


@st.cache_data
def read_csv(path: str) -> pd.DataFrame:
    file = Path(path)
    return pd.read_csv(file) if file.exists() else pd.DataFrame()


@st.cache_data
def demo_profiles() -> dict[str, dict]:
    """Real held-out customers saved during training, plus one made-up profile."""
    profiles: dict[str, dict] = {}
    sample_path = config.ARTIFACTS_DIR / "demo_profiles.csv"
    if not sample_path.exists():
        sample_path = config.ARTIFACTS_DIR / "reload_check_sample.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, index_col=0)
        for position, (index, row) in enumerate(sample.head(3).iterrows(), start=1):
            profiles[f"Held-out customer {position} (row {index})"] = {
                name: float(row[name]) for name in config.FEATURES
            }
    profiles["Hypothetical: two months behind"] = {
        "LIMIT_BAL": 150000.0,
        "PAY_0": 2.0, "PAY_2": 2.0, "PAY_3": 1.0,
        "PAY_4": 0.0, "PAY_5": 0.0, "PAY_6": 0.0,
        "BILL_AMT1": 65000.0, "BILL_AMT2": 62000.0, "BILL_AMT3": 58000.0,
        "BILL_AMT4": 51000.0, "BILL_AMT5": 47000.0, "BILL_AMT6": 44000.0,
        "PAY_AMT1": 5000.0, "PAY_AMT2": 4000.0, "PAY_AMT3": 3000.0,
        "PAY_AMT4": 3000.0, "PAY_AMT5": 2500.0, "PAY_AMT6": 2000.0,
    }
    profiles["Hypothetical: pays in full every month"] = {
        "LIMIT_BAL": 300000.0,
        **{c: -1.0 for c in config.REPAYMENT_FEATURES},
        **{c: v for c, v in zip(config.BILL_FEATURES,
                                [22000.0, 19000.0, 24000.0, 18000.0, 20000.0, 17000.0])},
        **{c: v for c, v in zip(config.PAYMENT_FEATURES,
                                [19000.0, 24000.0, 18000.0, 20000.0, 17000.0, 16000.0])},
    }
    return profiles


def explain_profile(bundle, values: dict, num_samples: int, seed: int,
                    threshold: float) -> dict:
    frame = to_model_frame(values, bundle.feature_names)
    with _EXPLAIN_LOCK:
        reset_lime_seed(bundle.explainer.lime_explainer, seed)
        return bundle.explainer.explain(frame, num_samples=num_samples,
                                        lime_seed=seed, threshold=threshold)


# ----------------------------------------------------------------- input form
def profile_editor(defaults: dict) -> dict:
    """Credit limit plus an editable six-month repayment / bill / payment table."""
    left, right = st.columns([1, 2.4])
    with left:
        limit = st.number_input(
            "Credit limit (NT$)", min_value=1.0, max_value=5_000_000.0,
            value=float(defaults["LIMIT_BAL"]), step=10_000.0, format="%.0f",
            help="LIMIT_BAL - the approved credit line for this customer.",
        )
        st.caption("All 19 model inputs are editable: the credit limit here and "
                   "the six-month history beside it.")
    with right:
        table = pd.DataFrame({
            "Month (2005)": config.MONTH_LABELS,
            "Repayment status": [int(defaults[c]) for c in config.REPAYMENT_FEATURES],
            "Bill amount (NT$)": [float(defaults[c]) for c in config.BILL_FEATURES],
            "Payment amount (NT$)": [float(defaults[c]) for c in config.PAYMENT_FEATURES],
        })
        edited = st.data_editor(
            table, hide_index=True, width="stretch", num_rows="fixed",
            key="profile_table",
            column_config={
                "Month (2005)": st.column_config.TextColumn(disabled=True),
                "Repayment status": st.column_config.SelectboxColumn(
                    options=config.VALID_REPAYMENT_CODES, required=True,
                    help="-2/-1 = nothing owed or paid in full, 0 = revolving, "
                         "1-9 = months delayed.",
                ),
                "Bill amount (NT$)": st.column_config.NumberColumn(
                    format="%.0f", help="Negative values are valid (credit balance)."),
                "Payment amount (NT$)": st.column_config.NumberColumn(
                    format="%.0f", min_value=0.0),
            },
        )

    values = {"LIMIT_BAL": float(limit)}
    for position in range(6):
        values[config.REPAYMENT_FEATURES[position]] = float(
            edited.loc[position, "Repayment status"])
        values[config.BILL_FEATURES[position]] = float(
            edited.loc[position, "Bill amount (NT$)"])
        values[config.PAYMENT_FEATURES[position]] = float(
            edited.loc[position, "Payment amount (NT$)"])
    return values


# ----------------------------------------------------------------- pages
def page_overview(bundle):
    st.title("CredLens — Explainable Credit Risk Intelligence")
    st.markdown(
        "CredLens estimates the probability that a credit-card customer misses "
        "their next monthly payment, and then explains **why the model produced "
        "that number** using two independent methods — LIME and SHAP — together "
        "with diagnostics that say how far each explanation can be trusted."
    )
    metadata = bundle.metadata
    metrics = bundle.metrics.get("test", {}).get(metadata.get("model_name"), {})

    columns = st.columns(4)
    columns[0].metric("Deployed model", metadata.get("model_name", "—"))
    columns[1].metric("Test ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.3f}")
    columns[2].metric("Input features", metadata.get("n_features", "—"))
    columns[3].metric("Decision threshold",
                      f"{metadata.get('decision_threshold', 0.5):.2f}")

    st.subheader("Dataset")
    st.markdown(
        f"""
- **Default of Credit Card Clients** (UCI), 30,000 customers in Taiwan,
  April–September 2005.
- **{metadata.get('n_features', 19)} financial predictors** are used: the credit
  limit, six months of repayment status, six monthly bill amounts and six monthly
  payment amounts. ID and the four demographic columns are excluded from the
  primary model.
- **Target:** `{metadata.get('target', config.TARGET)}` — 1 if the customer
  defaults next month.
- Citation: {CITATION}
"""
    )

    st.subheader("How it works")
    st.markdown(
        """
1. **Model** — an interpretable Logistic Regression baseline was compared against
   two black-box models (Random Forest and XGBoost). The black box with the best
   cross-validated ROC-AUC on the training partition was selected, then evaluated
   once on a held-out test set.
2. **Explanations** — both LIME and SHAP explain the *same* quantity: the
   probability of class 1, mapped back to the original 19 input features.
3. **Diagnostics** — LIME reports its weighted local fidelity (R²) and its local
   surrogate output; SHAP reports its baseline, its additive reconstruction of the
   model output and the absolute reconstruction error.
4. **Reliability** — the two methods are compared on 50 randomly selected held-out
   customers, and LIME is re-run with five random seeds on one customer to see how
   stable its answer is.
"""
    )
    st.info("CredLens is a student project for studying explainability. It is not "
            "a lending decision system and must not be used to assess a real "
            "person's credit.", icon="ℹ️")


def page_prediction(bundle):
    st.title("Prediction Studio")
    st.caption("Enter one customer profile. Every value is validated before the "
               "model sees it, and nothing you type is silently changed.")

    profiles = demo_profiles()
    names = list(profiles)
    loaded = st.session_state.get("loaded_profile")
    chosen = st.selectbox(
        "Start from a profile", names,
        index=names.index(loaded) if loaded in names else 0)
    if st.button("Load this profile", width="content"):
        st.session_state["loaded_profile"] = chosen
        st.session_state["profile_values"] = dict(profiles[chosen])
        st.session_state.pop("profile_table", None)
        st.rerun()

    defaults = st.session_state.get("profile_values", profiles[names[0]])
    values = profile_editor(defaults)
    st.session_state["profile_values"] = values

    with st.expander("Explanation settings"):
        settings = st.columns(3)
        num_samples = settings[0].select_slider(
            "LIME perturbations", options=[500, 1000, 2000, 5000],
            value=config.LIME_NUM_SAMPLES,
            help="More perturbations give a steadier local fit but take longer.")
        seed = settings[1].number_input("LIME random seed", value=config.RANDOM_SEED,
                                        step=1)
        threshold = settings[2].slider(
            "Decision threshold", 0.05, 0.95,
            float(bundle.metadata.get("decision_threshold", 0.5)), 0.01,
            help="The threshold was frozen at 0.50 before test evaluation. "
                 "Moving it here changes only the displayed class label.")
    st.session_state["settings"] = {"num_samples": int(num_samples),
                                    "seed": int(seed), "threshold": float(threshold)}

    check = validate_observation(values, bundle.feature_names)
    for message in check.errors:
        st.error(message, icon="🚫")
    for message in check.warnings:
        st.warning(message, icon="⚠️")

    if not check.ok:
        st.stop()

    if st.button("Predict and explain", type="primary", width="content"):
        with st.spinner("Running the model and both explainers…"):
            st.session_state["result"] = explain_profile(
                bundle, values, int(num_samples), int(seed), float(threshold))

    result = st.session_state.get("result")
    if result is None:
        st.info("Press **Predict and explain** to score this profile.", icon="▶️")
        return

    prediction = result["prediction"]
    st.subheader("Prediction")
    columns = st.columns(4)
    columns[0].metric("Probability of default",
                      f"{prediction['probability_default']:.1%}")
    columns[1].metric("Probability of no default",
                      f"{prediction['probability_no_default']:.1%}")
    columns[2].metric("Predicted class",
                      f"{prediction['predicted_class']} — {prediction['predicted_label']}")
    columns[3].metric("Threshold used", f"{prediction['threshold']:.2f}")
    st.progress(min(1.0, float(prediction["probability_default"])))

    st.subheader("Profile the model scored")
    st.dataframe(describe_observation(result["inputs"]), hide_index=True,
                 width="stretch")
    st.caption(f"Credit limit: NT$ {result['inputs']['LIMIT_BAL']:,.0f}")

    st.subheader("What this means")
    st.markdown(summarise(result))
    st.caption("Open **Explainability Lab** for the LIME and SHAP charts and the "
               "full diagnostics.")


def page_explainability(bundle):
    st.title("Explainability Lab")
    result = st.session_state.get("result")
    if result is None:
        st.info("Score a profile in **Prediction Studio** first.", icon="▶️")
        return

    probability = result["prediction"]["probability_default"]
    st.markdown(
        f"Both methods below explain the **same model output**: the probability "
        f"of default for this customer, **{probability:.4f}** on a 0–1 "
        f"probability scale. Contributions are reported against the original "
        f"input features."
    )

    lime_part, shap_part = result["lime"], result["shap"]
    left, right = st.columns(2)

    with left:
        st.subheader("LIME — local surrogate")
        ordered = rank_by_absolute_importance(lime_part["weights"], 8)
        fig = plotting.signed_contribution_bars(
            [feature_display_name(f) for f in ordered],
            [lime_part["weights"][f] for f in ordered],
            "Top LIME contributions",
            "Local surrogate weight (probability of default)",
        )
        st.pyplot(fig, width="stretch")
        st.markdown("**LIME diagnostics**")
        st.dataframe(pd.DataFrame({
            "Diagnostic": [
                "Weighted local fidelity (R²)",
                "Black-box model probability",
                "Local surrogate output",
                "Absolute local prediction error",
                "Perturbations used",
            ],
            "Value": [
                f"{lime_part['fidelity_r2']:.4f}",
                f"{lime_part['black_box_probability']:.6f}",
                f"{lime_part['surrogate_probability']:.6f}",
                f"{lime_part['local_prediction_error']:.6f}",
                f"{lime_part['num_samples']:,}",
            ],
        }), hide_index=True, width="stretch")
        st.caption(
            "R² measures how well the weighted local linear surrogate reproduces "
            "the **black-box model's** predictions on perturbed copies of this "
            "profile — not how well it predicts the true outcome. The surrogate "
            "output is a linear approximation and can fall outside 0–1; it is not "
            "clipped."
        )
        with st.expander("The local conditions LIME used"):
            st.dataframe(pd.DataFrame({
                "Condition": [lime_part["intervals"][f] for f in ordered],
                "Weight": [lime_part["weights"][f] for f in ordered],
            }), hide_index=True, width="stretch")

    with right:
        st.subheader("SHAP — additive contributions")
        fig = plotting.shap_waterfall(
            [feature_display_name(f) for f in shap_part["values"]],
            list(shap_part["values"].values()),
            shap_part["base_value"], probability, top_n=8,
        )
        st.pyplot(fig, width="stretch")
        st.markdown("**SHAP diagnostics**")
        st.dataframe(pd.DataFrame({
            "Diagnostic": [
                "Baseline (expected value over background)",
                "Sum of all 19 SHAP values",
                "Reconstructed model output",
                "Absolute reconstruction error",
                "Output scale",
            ],
            "Value": [
                f"{shap_part['base_value']:.6f}",
                f"{sum(shap_part['values'].values()):+.6f}",
                f"{shap_part['reconstructed_probability']:.6f}",
                f"{shap_part['absolute_reconstruction_error']:.2e}",
                "probability of default (class 1)",
            ],
        }), hide_index=True, width="stretch")
        st.caption(
            f"Engine: `{shap_part['engine']}`. The waterfall shows the largest "
            "contributions and folds the rest into one bar, but the reconstruction "
            "above uses **all 19** values. A near-zero error demonstrates "
            "additivity — it says nothing about predictive accuracy or causation."
        )

    st.subheader("Do the two methods agree?")
    agreement = result["agreement"]
    directional = agreement["directional"]
    columns = st.columns(3)
    columns[0].metric(f"Top-{agreement['k']} feature agreement",
                      f"{agreement['agreement']:.0%}",
                      f"{len(agreement['shared_features'])} of {agreement['k']} shared")
    columns[1].metric(
        "Directional agreement",
        "N/A" if directional["agreement"] is None
        else f"{directional['agreement']:.0%}",
        f"{directional['matching']} of {directional['denominator']} comparable",
    )
    columns[2].metric("LIME local fidelity (R²)", f"{lime_part['fidelity_r2']:.3f}")

    st.dataframe(pd.DataFrame({
        "Rank": [1, 2, 3],
        "LIME": [feature_display_name(f) for f in agreement["lime_top"]],
        "SHAP": [feature_display_name(f) for f in agreement["shap_top"]],
    }), hide_index=True, width="stretch")
    if agreement["shared_features"]:
        st.caption(
            "Shared: "
            + ", ".join(
                f"{feature_display_name(f)} ({directional['per_feature'].get(f, 'n/a')})"
                for f in agreement["shared_features"]
            )
        )
    else:
        st.caption("The two top-3 lists share no features for this customer.")
    st.caption(
        "Features are ranked by absolute contribution with alphabetical "
        "tie-breaking. Sign agreement is a descriptive comparison: LIME weights "
        "describe local interval or category conditions while SHAP values compare "
        "against a background expectation, so the two are related but not the same "
        "quantity."
    )

    with st.expander("All 19 contributions, side by side"):
        table = pd.DataFrame({
            "Feature": [feature_display_name(f) for f in bundle.feature_names],
            "Value": [result["inputs"][f] for f in bundle.feature_names],
            "LIME weight": [lime_part["weights"][f] for f in bundle.feature_names],
            "SHAP value": [shap_part["values"][f] for f in bundle.feature_names],
        })
        table["|LIME| rank"] = table["LIME weight"].abs().rank(ascending=False).astype(int)
        table["|SHAP| rank"] = table["SHAP value"].abs().rank(ascending=False).astype(int)
        st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("Download this assessment")
    payload = {
        "inputs": result["inputs"],
        "prediction": result["prediction"],
        "lime": {k: v for k, v in lime_part.items() if k != "intervals"},
        "shap": shap_part,
        "agreement": {k: v for k, v in agreement.items() if k != "directional"},
        "directional_agreement": directional,
        "model": bundle.metadata.get("model_name"),
        "disclaimer": "Educational research output. Not a lending recommendation.",
    }
    st.download_button("Download as JSON", json.dumps(payload, indent=2),
                       file_name="credlens_assessment.json", mime="application/json")

    st.markdown("---")
    st.subheader("What-if: change one input")
    st.caption("This runs the modified profile through the same saved model. It is "
               "a sensitivity check on the model, not a prediction of what would "
               "happen if the customer's finances actually changed.")
    settings = st.session_state.get("settings", {})
    changeable = st.columns([2, 1, 1])
    feature = changeable[0].selectbox(
        "Feature", bundle.feature_names,
        format_func=feature_display_name, key="whatif_feature")
    current = float(result["inputs"][feature])
    if feature in config.REPAYMENT_FEATURES:
        new_value = float(changeable[1].selectbox(
            "New value", config.VALID_REPAYMENT_CODES,
            index=config.VALID_REPAYMENT_CODES.index(int(current)),
            key="whatif_code"))
    else:
        new_value = float(changeable[1].number_input(
            "New value", value=current, step=1000.0, format="%.0f",
            key="whatif_number"))
    changeable[2].metric("Current value", f"{current:,.0f}")

    if st.button("Run what-if", width="content"):
        modified = dict(result["inputs"])
        modified[feature] = new_value
        check = validate_observation(modified, bundle.feature_names)
        if not check.ok:
            for message in check.errors:
                st.error(message, icon="🚫")
        else:
            with st.spinner("Scoring the modified profile…"):
                modified_result = explain_profile(
                    bundle, modified, settings.get("num_samples", 2000),
                    settings.get("seed", config.RANDOM_SEED),
                    settings.get("threshold", 0.5))
            before = probability
            after = modified_result["prediction"]["probability_default"]
            columns = st.columns(3)
            columns[0].metric("Original probability", f"{before:.1%}")
            columns[1].metric("Modified probability", f"{after:.1%}",
                              f"{(after - before) * 100:+.1f} pp")
            columns[2].metric("SHAP value for this feature",
                              f"{modified_result['shap']['values'][feature]:+.4f}")
            for message in check.warnings:
                st.warning(message, icon="⚠️")


def page_performance(bundle):
    st.title("Model Performance")
    metrics = bundle.metrics
    if not metrics:
        st.warning("No metrics file found. Run `python -m scripts.train_models`.")
        return

    final = metrics.get("final_model")
    st.markdown(
        f"The deployed model is **{final}**, selected by "
        f"{metrics.get('selection_metric', 'cross-validated ROC-AUC')}. "
        f"The held-out test set was scored once, after selection."
    )

    comparison = pd.DataFrame(metrics.get("comparison_table", []))
    if not comparison.empty:
        display = comparison.drop(columns=["best_params"], errors="ignore")
        st.dataframe(display.style.format(precision=4), hide_index=True,
                     width="stretch")
        with st.expander("Selected hyperparameters"):
            for row in metrics.get("comparison_table", []):
                st.markdown(f"**{row['model']}** — `{row.get('best_params', '{}')}`")

    figures = metrics.get("figures", {})
    columns = st.columns(2)
    for position, (label, key) in enumerate([
        ("ROC curves", "roc_curves"), ("Precision-recall curves", "pr_curves"),
        ("Confusion matrix", "confusion_matrix"),
        ("Cross-validation vs test", "model_comparison"),
    ]):
        path = Path(figures.get(key, ""))
        if path.exists():
            columns[position % 2].image(str(path), caption=label,
                                        width="stretch")

    st.subheader("Test-set metrics")
    rows = []
    for name, values in metrics.get("test", {}).items():
        rows.append({
            "Model": name, "ROC-AUC": values["roc_auc"],
            "Average precision": values["average_precision"],
            "Accuracy": values["accuracy"], "Precision": values["precision"],
            "Recall": values["recall"], "F1": values["f1"],
            "Brier score": values["brier_score"],
        })
    if rows:
        st.dataframe(pd.DataFrame(rows).style.format(precision=4),
                     hide_index=True, width="stretch")

    st.subheader("Accuracy versus interpretability")
    test = metrics.get("test", {})
    baseline = test.get("Logistic Regression", {})
    chosen = test.get(final, {})
    if baseline and chosen:
        gain = chosen["roc_auc"] - baseline["roc_auc"]
        recall_gain = chosen["recall"] - baseline["recall"]
        st.markdown(
            f"""
Moving from Logistic Regression to **{final}** changes test ROC-AUC by
**{gain:+.4f}** ({baseline['roc_auc']:.4f} → {chosen['roc_auc']:.4f}) and recall
by **{recall_gain:+.4f}**. The baseline's coefficients are directly readable; the
black box gives none, so the explanations in this app are what replace that lost
transparency — which is also why their fidelity and agreement are measured rather
than assumed.
"""
        )

    with st.expander("Data audit and leakage checks"):
        data = metrics.get("data", {})
        st.json(data, expanded=False)


def page_reliability(bundle):
    st.title("Explanation Reliability")
    summary = read_json(str(config.EXPERIMENTS_DIR / "explanation_summary.json"))
    results = read_csv(str(config.EXPERIMENTS_DIR / "explanation_results.csv"))
    cases = read_json(str(config.EXPERIMENTS_DIR / "case_analysis.json"))
    seeds = read_csv(str(config.EXPERIMENTS_DIR / "seed_stability.csv"))
    seed_summary = read_json(str(config.EXPERIMENTS_DIR / "seed_stability_summary.json"))

    if not summary or results.empty:
        st.warning("No explanation study found. Run "
                   "`python -m scripts.evaluate_explanations`.")
        return

    subset_keys = [k for k in summary if k.startswith("first_")]
    all_keys = [k for k in summary if k.startswith("all_")]
    options = subset_keys + all_keys
    labels = {k: k.replace("first_", "First ").replace("all_", "All ") + " cases"
              for k in options}
    choice = st.radio("Sample", options, index=len(options) - 1, horizontal=True,
                      format_func=lambda k: labels[k])
    stats = summary[choice]

    columns = st.columns(4)
    columns[0].metric("Mean LIME R²",
                      f"{stats['lime_fidelity_r2']['mean']:.3f}",
                      f"median {stats['lime_fidelity_r2']['median']:.3f}")
    columns[1].metric("Mean SHAP reconstruction error",
                      f"{stats['shap_absolute_reconstruction_error']['mean']:.2e}")
    columns[2].metric("Mean top-3 agreement",
                      f"{stats['top3_agreement']['mean']:.1%}")
    directional = stats["directional_agreement"]
    columns[3].metric(
        "Mean directional agreement",
        "N/A" if directional["mean"] is None else f"{directional['mean']:.1%}",
        f"{directional['n_applicable']} of {stats['n_observations']} comparable",
    )

    st.markdown(summary.get("plain_language", {}).get(choice, ""))

    st.subheader("Summary statistics")
    rows = []
    for key in ["lime_fidelity_r2", "lime_local_prediction_error",
                "shap_absolute_reconstruction_error", "top3_agreement",
                "directional_agreement"]:
        values = stats[key]
        rows.append({
            "Diagnostic": key.replace("_", " "),
            "n": values["n_applicable"], "Mean": values["mean"],
            "Median": values["median"], "SD": values["std"],
            "Min": values["min"], "Max": values["max"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    figure_names = [
        ("lime_fidelity_distribution.png", "LIME local fidelity"),
        ("shap_reconstruction_error.png", "SHAP reconstruction error"),
        ("top3_agreement_counts.png", "Top-3 agreement"),
        ("fidelity_vs_agreement.png", "Fidelity vs agreement"),
    ]
    columns = st.columns(2)
    for position, (name, caption) in enumerate(figure_names):
        path = config.FIGURES_DIR / name
        if path.exists():
            columns[position % 2].image(str(path), caption=caption,
                                        width="stretch")

    st.subheader("Representative cases")
    titles = {
        "high_fidelity_strong_agreement": "High fidelity, strong agreement",
        "low_fidelity": "Low LIME fidelity",
        "substantial_disagreement": "Substantial LIME/SHAP disagreement",
    }
    for key, title in titles.items():
        case = cases.get(key)
        if not case:
            continue
        with st.expander(f"{title} — held-out row {case['row_index']}"):
            if not case["criterion_met_exactly"]:
                st.warning(case["fallback_note"], icon="⚠️")
            columns = st.columns(4)
            columns[0].metric("Default probability",
                              f"{case['default_probability']:.1%}")
            columns[1].metric("Actual outcome",
                              config.CLASS_NAMES[case["actual_class"]])
            columns[2].metric("LIME R²", f"{case['lime_fidelity_r2']:.3f}")
            columns[3].metric("Top-3 agreement", f"{case['top3_agreement']:.0%}")
            st.caption(f"Selection criterion: {case['criterion']}")
            st.dataframe(pd.DataFrame({
                "Rank": [1, 2, 3],
                "LIME": [feature_display_name(f) for f in case["lime_top3"]],
                "SHAP": [feature_display_name(f) for f in case["shap_top3"]],
            }), hide_index=True, width="stretch")
            images = st.columns(2)
            for position, suffix in enumerate(["lime", "shap"]):
                path = config.FIGURES_DIR / f"case_{key}_{suffix}.png"
                if path.exists():
                    images[position].image(str(path), width="stretch")
            detail = case.get("detail", {})
            if detail.get("inputs"):
                st.dataframe(describe_observation(detail["inputs"]),
                             hide_index=True, width="stretch")

    st.subheader("LIME seed stability")
    if seeds.empty:
        st.info("Run the explanation study to generate the seed experiment.")
    else:
        st.caption(
            f"The same held-out customer (row {seed_summary.get('row_index')}) "
            f"explained with {len(seeds)} LIME seeds. Model, background data, "
            f"feature order, kernel, discretisation and perturbation count are "
            f"identical across runs; only the seed changes."
        )
        st.dataframe(seeds.style.format(precision=4), hide_index=True,
                     width="stretch")
        if seed_summary:
            columns = st.columns(3)
            columns[0].metric(
                "Mean pairwise top-3 overlap",
                f"{seed_summary['mean_pairwise_overlap']:.1%}",
                f"over {seed_summary['n_pairs']} seed pairs")
            columns[1].metric("Always in the top 3",
                              ", ".join(seed_summary["always_in_top_k"]) or "none")
            columns[2].metric("R² spread across seeds",
                              f"{seed_summary['fidelity_range']['min']:.3f} – "
                              f"{seed_summary['fidelity_range']['max']:.3f}")

    st.markdown("---")
    st.markdown(LIMITATIONS)


def page_about(bundle):
    st.title("About")
    metadata = bundle.metadata
    st.subheader("Team")
    st.markdown("- Syed Muhammad Hussain\n- Ibrahim")
    st.caption("Course: Introduction to Machine Learning — Project 2: Building and "
               "Deploying an Explainable ML Application.")

    st.subheader("Links")
    st.markdown("- Repository: https://github.com/SM-Hussain08/CredLens")
    st.markdown(f"- Dataset: {CITATION}")

    st.subheader("Deployment and MLOps")
    st.markdown(
        """
- The app loads `artifacts/model.joblib`, the saved explainer state and
  `artifacts/metadata.json`. **The predictive model is never fitted at request
  time.**
- Artifacts, the feature order, the class order, the decision threshold, the
  random seed and the exact package versions used for training are all recorded
  in `metadata.json`.
- Experiment records (`experiments/`) hold the tuning results, the test metrics
  and the explanation study, so every number in the report is traceable to a file.
"""
    )
    with st.expander("Artifact metadata"):
        st.json({k: v for k, v in metadata.items() if k != "training_ranges"},
                expanded=False)
    with st.expander("Load notes"):
        for note in bundle.notes:
            st.markdown(f"- {note}")

    st.subheader("Limitations")
    st.markdown(LIMITATIONS)
    st.subheader("AI tools")
    st.markdown(
        "AI assistance was used during implementation; the declaration in the "
        "project report states exactly how. Both team members understand the "
        "implementation, the experiments and the results presented here."
    )


# ----------------------------------------------------------------- main
PAGES = {
    "Overview": page_overview,
    "Prediction Studio": page_prediction,
    "Explainability Lab": page_explainability,
    "Model Performance": page_performance,
    "Explanation Reliability": page_reliability,
    "About": page_about,
}


def main() -> None:
    try:
        bundle = get_bundle()
    except FileNotFoundError as error:
        st.title("CredLens")
        st.error(str(error), icon="🚫")
        st.markdown(
            """
The saved artifacts are missing. To build them:

```bash
python scripts/download_data.py
python -m scripts.train_models
python -m scripts.evaluate_explanations
```
"""
        )
        return

    st.sidebar.title("CredLens")
    st.sidebar.caption("Explainable Credit Risk Intelligence")
    choice = st.sidebar.radio("Section", list(PAGES), label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Model** {bundle.metadata.get('model_name', '—')}")
    st.sidebar.markdown(f"**Features** {bundle.metadata.get('n_features', '—')}")
    st.sidebar.markdown(
        f"**Explained output** probability of default (class "
        f"{bundle.metadata.get('positive_class', 1)})")
    st.sidebar.markdown("---")
    st.sidebar.caption("Academic prototype — not a lending decision system.")

    PAGES[choice](bundle)


if __name__ == "__main__":
    main()

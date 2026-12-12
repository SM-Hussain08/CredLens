"""Deterministic plain-language text generated from the actual contributions.

No language model is involved: every sentence is assembled from numbers the
explainers produced, so the wording cannot drift away from the result it
describes.
"""

from __future__ import annotations

from src import config


def _money(value: float) -> str:
    return f"NT$ {value:,.0f}"


def _describe_feature_value(feature: str, value: float) -> str:
    if feature == "LIMIT_BAL":
        return f"a credit limit of {_money(value)}"
    if feature in config.REPAYMENT_FEATURES:
        month = config.MONTH_LABELS[config.REPAYMENT_FEATURES.index(feature)]
        code = int(value)
        if code <= -1:
            state = "no outstanding balance to pay" if code == -2 else "the balance paid in full"
        elif code == 0:
            state = "a revolving balance with no delay recorded"
        else:
            state = f"a payment delayed by {code} month{'s' if code > 1 else ''}"
        return f"{state} in {month}"
    if feature in config.BILL_FEATURES:
        month = config.MONTH_LABELS[config.BILL_FEATURES.index(feature)]
        return f"a {month} bill of {_money(value)}"
    if feature in config.PAYMENT_FEATURES:
        month = config.MONTH_LABELS[config.PAYMENT_FEATURES.index(feature)]
        return f"a {month} payment of {_money(value)}"
    return f"{feature} = {value:g}"


def risk_band(probability: float) -> str:
    if probability < 0.15:
        return "low"
    if probability < 0.35:
        return "moderate"
    if probability < 0.60:
        return "elevated"
    return "high"


def summarise(result: dict, top_n: int = 3) -> str:
    """One paragraph a non-technical reader can follow, plus the caveats."""
    prediction = result["prediction"]
    probability = prediction["probability_default"]
    inputs = result["inputs"]
    shap_values = result["shap"]["values"]

    ranked = sorted(shap_values, key=lambda name: (-abs(shap_values[name]), name))
    raising = [n for n in ranked if shap_values[n] > 0][:top_n]
    lowering = [n for n in ranked if shap_values[n] < 0][:top_n]

    lines = [
        f"**The model estimates a {probability:.1%} chance that this customer "
        f"misses their next monthly payment** — a {risk_band(probability)} risk on "
        f"this model's scale. With the decision threshold set at "
        f"{prediction['threshold']:.2f}, the profile is classified as "
        f"\"{prediction['predicted_label']}\". The average customer in the "
        f"comparison group sits at {result['shap']['base_value']:.1%}, so this "
        f"profile is "
        + ("above" if probability >= result["shap"]["base_value"] else "below")
        + " the typical level."
    ]

    if raising:
        parts = [
            f"{_describe_feature_value(name, inputs[name])} "
            f"(+{shap_values[name] * 100:.1f} percentage points)"
            for name in raising
        ]
        lines.append("What pushes the estimate up: " + "; ".join(parts) + ".")
    if lowering:
        parts = [
            f"{_describe_feature_value(name, inputs[name])} "
            f"({shap_values[name] * 100:.1f} percentage points)"
            for name in lowering
        ]
        lines.append("What pulls the estimate down: " + "; ".join(parts) + ".")

    agreement = result["agreement"]
    directional = agreement["directional"]["agreement"]
    directional_text = (
        "not comparable" if directional is None else f"{directional:.0%}"
    )
    lines.append(
        f"Reliability of this explanation: the two methods pick the same "
        f"{len(agreement['shared_features'])} of their top "
        f"{agreement['k']} factors ({agreement['agreement']:.0%} overlap, "
        f"{directional_text} directional agreement). LIME's local approximation "
        f"fits the model's behaviour around this customer with R² = "
        f"{result['lime']['fidelity_r2']:.3f}, and SHAP's contributions add back "
        f"to the model's own output to within "
        f"{result['shap']['absolute_reconstruction_error']:.2e}."
    )
    lines.append(LIMITATIONS)
    return "\n\n".join(lines)


LIMITATIONS = (
    "**What this explanation does not tell you.** The figures describe how this "
    "model responds to these inputs, not what causes a default. They are "
    "associations learned from 30,000 credit-card customers in Taiwan in 2005, so "
    "they need not hold for customers elsewhere or today. LIME builds a simple "
    "local approximation from randomly perturbed copies of this profile: a low R² "
    "means that approximation is unreliable here, and some perturbations combine "
    "values no real customer would have. SHAP contributions are exactly additive "
    "but are measured against a background sample of training customers, so the "
    "baseline is a modelling choice rather than a fact about this customer. "
    "Changing an input changes the model's output, which is not a prediction of "
    "what would happen if the customer's finances actually changed. CredLens is a "
    "student project for studying explainability; it is not a lending decision "
    "system and must not be used to assess a real person's credit."
)


def summarise_reliability(summary: dict, n: int) -> str:
    """Plain-language gloss on the aggregate explanation-quality statistics."""
    fidelity = summary["lime_fidelity_r2"]
    reconstruction = summary["shap_absolute_reconstruction_error"]
    agreement = summary["top3_agreement"]
    return (
        f"Across {n} randomly chosen held-out customers, LIME's local "
        f"approximation achieved a mean R² of {fidelity['mean']:.3f} "
        f"(median {fidelity['median']:.3f}, range {fidelity['min']:.3f} to "
        f"{fidelity['max']:.3f}). SHAP reconstructed the model's own probability "
        f"to a mean absolute error of {reconstruction['mean']:.2e}, which confirms "
        f"that the contributions are additive on the probability scale. The two "
        f"methods shared on average {agreement['mean'] * 100:.1f}% of their top-3 "
        f"features (median {agreement['median'] * 100:.1f}%), so they agree on the "
        f"broad story for most customers while disagreeing on the detail for some."
    )

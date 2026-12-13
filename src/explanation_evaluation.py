"""The explanation-reliability study: 50 held-out cases, representative cases
and the five-seed LIME stability experiment.

Every number produced here comes from running the same explanation code the app
runs. Nothing is hard-coded or illustrative.
"""

from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from src import config, plotting
from src.explainability import rank_by_absolute_importance

METRIC_COLUMNS = [
    "lime_fidelity_r2",
    "lime_local_prediction_error",
    "shap_absolute_reconstruction_error",
    "top3_agreement",
    "directional_agreement",
]


# --------------------------------------------------------------- sampling
def select_evaluation_sample(X_test: pd.DataFrame, n: int | None = None,
                             seed: int | None = None) -> pd.DataFrame:
    """Draw the evaluation cases once, with a fixed seed, and keep their order.

    The first 30 rows of the result are the subset reported separately, so the
    30-case and 50-case summaries describe nested samples.
    """
    n = config.EXPLANATION_SAMPLE_SIZE if n is None else n
    seed = config.RANDOM_SEED if seed is None else seed
    n = min(n, len(X_test))
    return X_test.sample(n=n, random_state=seed)


# --------------------------------------------------------------- the study
def evaluate_explanations(explainer, X_sample: pd.DataFrame, y_sample: pd.Series,
                          num_samples: int | None = None, lime_seed: int | None = None,
                          verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Explain every sampled observation; return a tidy frame and the raw details."""
    lime_seed = config.RANDOM_SEED if lime_seed is None else lime_seed
    rows, details = [], {}
    started = time.perf_counter()

    for position, (index, observation) in enumerate(X_sample.iterrows(), start=1):
        result = explainer.explain(observation, num_samples=num_samples,
                                   lime_seed=lime_seed)
        lime_values = result["lime"]["weights"]
        shap_values = result["shap"]["values"]
        overlap = result["agreement"]
        direction = overlap["directional"]

        rows.append({
            "position": position,
            "row_index": int(index),
            "actual_class": int(y_sample.loc[index]),
            "predicted_class": int(result["prediction"]["predicted_class"]),
            "default_probability": result["prediction"]["probability_default"],
            "lime_fidelity_r2": result["lime"]["fidelity_r2"],
            "lime_surrogate_probability": result["lime"]["surrogate_probability"],
            "lime_local_prediction_error": result["lime"]["local_prediction_error"],
            "shap_base_value": result["shap"]["base_value"],
            "shap_reconstructed_probability": result["shap"]["reconstructed_probability"],
            "shap_absolute_reconstruction_error":
                result["shap"]["absolute_reconstruction_error"],
            "lime_top1": overlap["lime_top"][0],
            "lime_top2": overlap["lime_top"][1],
            "lime_top3": overlap["lime_top"][2],
            "shap_top1": overlap["shap_top"][0],
            "shap_top2": overlap["shap_top"][1],
            "shap_top3": overlap["shap_top"][2],
            "shared_features": "|".join(overlap["shared_features"]),
            "n_shared": len(overlap["shared_features"]),
            "top3_agreement": overlap["agreement"],
            "directional_agreement": direction["agreement"],
            "directional_denominator": direction["denominator"],
            "directional_matching": direction["matching"],
        })
        details[int(index)] = {
            "inputs": result["inputs"],
            "prediction": result["prediction"],
            "lime_weights": lime_values,
            "lime_intervals": result["lime"]["intervals"],
            "shap_values": shap_values,
            "shap_base_value": result["shap"]["base_value"],
            "agreement": {k: v for k, v in overlap.items() if k != "directional"},
            "directional": direction,
            "diagnostics": {
                "lime_fidelity_r2": result["lime"]["fidelity_r2"],
                "lime_surrogate_probability": result["lime"]["surrogate_probability"],
                "lime_local_prediction_error": result["lime"]["local_prediction_error"],
                "shap_absolute_reconstruction_error":
                    result["shap"]["absolute_reconstruction_error"],
            },
        }
        if verbose and (position % 10 == 0 or position == len(X_sample)):
            print(f"  explained {position}/{len(X_sample)} "
                  f"({time.perf_counter() - started:.0f}s)")

    frame = pd.DataFrame(rows)
    return frame, details


# --------------------------------------------------------------- summaries
def _stats(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"n": 0, "n_applicable": 0, "mean": None, "median": None,
                "std": None, "min": None, "max": None}
    return {
        "n": int(len(series)),
        "n_applicable": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarise(frame: pd.DataFrame) -> dict:
    """Mean/median/SD/min/max per diagnostic. N/A directional values are excluded."""
    summary = {column: _stats(frame[column]) for column in METRIC_COLUMNS}
    summary["n_observations"] = int(len(frame))
    summary["n_shared_counts"] = {
        int(k): int(v) for k, v in frame["n_shared"].value_counts().sort_index().items()
    }
    summary["directional_not_applicable"] = int(
        frame["directional_agreement"].isna().sum()
    )
    summary["predicted_default_count"] = int((frame["predicted_class"] == 1).sum())
    summary["actual_default_count"] = int((frame["actual_class"] == 1).sum())
    summary["accuracy_on_sample"] = float(
        (frame["predicted_class"] == frame["actual_class"]).mean()
    )
    return summary


def summarise_subsets(frame: pd.DataFrame,
                      subset_size: int | None = None) -> dict:
    """The brief asks for 30 observations in one place and 50 in another, so both
    are reported: the first `subset_size` rows, and the whole sample."""
    subset_size = config.EXPLANATION_SUBSET_SIZE if subset_size is None else subset_size
    subset_size = min(subset_size, len(frame))
    return {
        f"first_{subset_size}": summarise(frame.head(subset_size)),
        f"all_{len(frame)}": summarise(frame),
        "note": (
            "Section 3 of the brief specifies 30 held-out observations and "
            "section 5 refers to 50. A single sample of 50 was drawn with a fixed "
            "seed and its first 30 rows form the nested 30-case subset, so both "
            "requirements are satisfied from one reproducible draw."
        ),
    }


# --------------------------------------------------------------- case analysis
def select_representative_cases(frame: pd.DataFrame, details: dict,
                                strong_agreement: float = 2 / 3,
                                reference_fidelity: float = 0.75,
                                reference_low_fidelity: float = 0.50,
                                reference_low_agreement: float = 1 / 3) -> dict:
    """Pick the three cases the brief asks for, as extremes of the observed sample.

    Each case is defined relative to what was actually observed rather than
    against a constant chosen in advance, because a fixed cut-off such as
    "R2 >= 0.75" is arbitrary: whether any case clears it depends on the model
    and the dataset, not on the explanation being good or bad. The absolute
    reference values are still reported, so the reader can see how the sample
    sits against them.

    These are presentation choices for selecting illustrative cases. They play no
    part in model selection or tuning, so nothing here can leak into the results.
    """
    cases: dict[str, dict] = {}

    def pack(name: str, row: pd.Series, criterion: str, exact: bool,
             fallback_note: str | None = None, context: str | None = None) -> None:
        index = int(row["row_index"])
        cases[name] = {
            "row_index": index,
            "criterion": criterion,
            "criterion_met_exactly": bool(exact),
            "fallback_note": fallback_note,
            "sample_context": context,
            "actual_class": int(row["actual_class"]),
            "predicted_class": int(row["predicted_class"]),
            "default_probability": float(row["default_probability"]),
            "lime_fidelity_r2": float(row["lime_fidelity_r2"]),
            "lime_surrogate_probability": float(row["lime_surrogate_probability"]),
            "lime_local_prediction_error": float(row["lime_local_prediction_error"]),
            "shap_base_value": float(row["shap_base_value"]),
            "shap_absolute_reconstruction_error":
                float(row["shap_absolute_reconstruction_error"]),
            "top3_agreement": float(row["top3_agreement"]),
            "directional_agreement": (None if pd.isna(row["directional_agreement"])
                                      else float(row["directional_agreement"])),
            "lime_top3": [row["lime_top1"], row["lime_top2"], row["lime_top3"]],
            "shap_top3": [row["shap_top1"], row["shap_top2"], row["shap_top3"]],
            "shared_features": [f for f in str(row["shared_features"]).split("|") if f],
            "detail": details.get(index, {}),
        }

    n = len(frame)
    above_reference = int((frame["lime_fidelity_r2"] >= reference_fidelity).sum())

    # Case 1: the best local fit among the cases where the two methods agree.
    agreeing = frame.loc[frame["top3_agreement"] >= strong_agreement]
    criterion = (f"strongest top-3 agreement observed (at least "
                 f"{strong_agreement:.2f}), and the highest LIME R2 among those")
    context = (f"{len(agreeing)} of {n} cases reached that level of agreement; "
               f"{above_reference} of {n} exceeded the conventional "
               f"R2 >= {reference_fidelity} mark.")
    if not agreeing.empty:
        best = agreeing.sort_values(
            ["top3_agreement", "lime_fidelity_r2"], ascending=False).iloc[0]
        pack("high_fidelity_strong_agreement", best, criterion, True, None, context)
    else:
        best = frame.loc[frame["lime_fidelity_r2"].idxmax()]
        pack("high_fidelity_strong_agreement", best, criterion, False,
             f"No case reached top-3 agreement of {strong_agreement:.2f}; the "
             f"highest-fidelity case in the sample is reported instead.", context)

    # Case 2: the weakest local fit observed.
    worst = frame.loc[frame["lime_fidelity_r2"].idxmin()]
    below_reference = int((frame["lime_fidelity_r2"] <= reference_low_fidelity).sum())
    pack("low_fidelity", worst, "lowest observed LIME R2 in the sample", True, None,
         f"{below_reference} of {n} cases fell at or below "
         f"R2 = {reference_low_fidelity}.")

    # Case 3: the weakest agreement observed, ties broken by the weaker local fit.
    # Observations already used for cases 1 and 2 are excluded, so the report
    # illustrates three distinct customers rather than describing one twice.
    used = {case["row_index"] for case in cases.values()}
    remaining = frame.loc[~frame["row_index"].isin(used)]
    pool = remaining if not remaining.empty else frame
    chosen = pool.sort_values(
        ["top3_agreement", "lime_fidelity_r2"], ascending=[True, True]).iloc[0]
    at_or_below = int((frame["top3_agreement"] <= reference_low_agreement).sum())
    pack("substantial_disagreement", chosen,
         "lowest observed top-3 agreement among the cases not already used above "
         "(ties broken by the lower LIME R2)", True, None,
         f"{at_or_below} of {n} cases sat at or below "
         f"{reference_low_agreement:.2f} agreement.")

    return cases


# --------------------------------------------------------------- seed stability
def seed_stability(build_lime_for_seed, explainer, observation,
                   seeds: list[int] | None = None, num_samples: int | None = None,
                   top_k: int | None = None, verbose: bool = True
                   ) -> tuple[pd.DataFrame, dict]:
    """Explain ONE observation with five LIME seeds, changing nothing else.

    The explainer is rebuilt per seed so the random state cannot leak between
    runs. Model, background data, feature order, kernel, discretisation and the
    number of perturbations are all held fixed.
    """
    seeds = list(config.LIME_SEEDS if seeds is None else seeds)
    top_k = config.TOP_K if top_k is None else top_k
    rows, contributions = [], {}
    original_lime = explainer.lime_explainer

    try:
        for seed in seeds:
            explainer.lime_explainer = build_lime_for_seed(seed)
            result = explainer.explain(observation, num_samples=num_samples,
                                       lime_seed=seed)
            weights = result["lime"]["weights"]
            ordered = rank_by_absolute_importance(weights, top_k)
            contributions[seed] = weights
            row = {
                "seed": seed,
                "lime_fidelity_r2": result["lime"]["fidelity_r2"],
                "lime_surrogate_probability": result["lime"]["surrogate_probability"],
                "black_box_probability": result["prediction"]["probability_default"],
                "lime_local_prediction_error": result["lime"]["local_prediction_error"],
                "top3_agreement_with_shap": result["agreement"]["agreement"],
            }
            for rank, name in enumerate(ordered, start=1):
                row[f"top{rank}"] = name
                row[f"top{rank}_weight"] = weights[name]
            rows.append(row)
            if verbose:
                print(f"  seed {seed:>5}: R2 = {row['lime_fidelity_r2']:.3f}, "
                      f"top-{top_k} = {ordered}")
    finally:
        explainer.lime_explainer = original_lime

    frame = pd.DataFrame(rows)
    summary = _seed_stability_summary(frame, contributions, seeds, top_k)
    return frame, summary


def _seed_stability_summary(frame: pd.DataFrame, contributions: dict,
                            seeds: list[int], top_k: int) -> dict:
    top_sets = {
        seed: set(rank_by_absolute_importance(contributions[seed], top_k))
        for seed in seeds
    }
    pairwise = []
    for left, right in itertools.combinations(seeds, 2):
        shared = top_sets[left] & top_sets[right]
        pairwise.append({
            "seed_a": left, "seed_b": right,
            "shared": sorted(shared),
            "overlap": len(shared) / top_k,
        })

    appearances: dict[str, int] = {}
    for members in top_sets.values():
        for name in members:
            appearances[name] = appearances.get(name, 0) + 1

    feature_names = list(next(iter(contributions.values())))
    spread = {}
    for name in feature_names:
        values = np.array([contributions[seed][name] for seed in seeds], dtype=float)
        spread[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }

    overlaps = [p["overlap"] for p in pairwise]
    return {
        "seeds": list(seeds),
        "top_k": top_k,
        "n_pairs": len(pairwise),
        "pairwise_overlap": pairwise,
        "mean_pairwise_overlap": float(np.mean(overlaps)),
        "min_pairwise_overlap": float(np.min(overlaps)),
        "max_pairwise_overlap": float(np.max(overlaps)),
        "always_in_top_k": sorted(n for n, c in appearances.items() if c == len(seeds)),
        "appearance_counts": dict(sorted(appearances.items(),
                                         key=lambda kv: (-kv[1], kv[0]))),
        "fidelity_range": {
            "min": float(frame["lime_fidelity_r2"].min()),
            "max": float(frame["lime_fidelity_r2"].max()),
            "std": float(frame["lime_fidelity_r2"].std(ddof=1))
            if len(frame) > 1 else 0.0,
        },
        "contribution_spread": spread,
    }


# --------------------------------------------------------------- figures
def write_explanation_figures(frame: pd.DataFrame) -> dict[str, str]:
    config.ensure_directories()
    paths = {}

    fig = plotting.distribution_hist(
        frame["lime_fidelity_r2"], "LIME weighted local fidelity (R2)",
        f"LIME local fidelity across {len(frame)} held-out cases",
        reference=float(frame["lime_fidelity_r2"].mean()),
        reference_label=f"mean {frame['lime_fidelity_r2'].mean():.3f}",
    )
    paths["lime_fidelity"] = str(plotting.save(
        fig, config.FIGURES_DIR / "lime_fidelity_distribution.png"))

    errors = frame["shap_absolute_reconstruction_error"].to_numpy(dtype=float)
    fig = plotting.distribution_hist(
        np.log10(np.clip(errors, 1e-18, None)),
        "log10 absolute reconstruction error",
        f"SHAP reconstruction error across {len(frame)} held-out cases",
    )
    paths["shap_reconstruction"] = str(plotting.save(
        fig, config.FIGURES_DIR / "shap_reconstruction_error.png"))

    counts = {int(k): int(v) for k, v in
              frame["n_shared"].value_counts().sort_index().items()}
    for key in range(0, 4):
        counts.setdefault(key, 0)
    fig = plotting.agreement_counts(counts)
    paths["agreement_counts"] = str(plotting.save(
        fig, config.FIGURES_DIR / "top3_agreement_counts.png"))

    fig = plotting.fidelity_vs_agreement(frame["lime_fidelity_r2"],
                                         frame["top3_agreement"])
    paths["fidelity_vs_agreement"] = str(plotting.save(
        fig, config.FIGURES_DIR / "fidelity_vs_agreement.png"))
    return paths


def write_case_figures(cases: dict) -> dict[str, str]:
    """Signed LIME bars and a SHAP waterfall for each representative case."""
    from src.config import feature_display_name

    config.ensure_directories()
    paths = {}
    for name, case in cases.items():
        detail = case.get("detail") or {}
        if not detail:
            continue
        lime_weights = detail["lime_weights"]
        shap_values = detail["shap_values"]
        ordered = rank_by_absolute_importance(lime_weights, 8)
        fig = plotting.signed_contribution_bars(
            [feature_display_name(f) for f in ordered],
            [lime_weights[f] for f in ordered],
            f"LIME contributions - case {case['row_index']}",
            "Local surrogate weight (probability of default)",
            subtitle=f"R2 = {case['lime_fidelity_r2']:.3f}, "
                     f"predicted probability "
                     f"{case['default_probability']:.3f}",
        )
        paths[f"{name}_lime"] = str(plotting.save(
            fig, config.FIGURES_DIR / f"case_{name}_lime.png"))

        fig = plotting.shap_waterfall(
            [feature_display_name(f) for f in shap_values],
            list(shap_values.values()),
            detail["shap_base_value"],
            case["default_probability"],
            top_n=8,
            title=f"SHAP waterfall - case {case['row_index']}",
        )
        paths[f"{name}_shap"] = str(plotting.save(
            fig, config.FIGURES_DIR / f"case_{name}_shap.png"))
    return paths


def save_json(payload: dict, path) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

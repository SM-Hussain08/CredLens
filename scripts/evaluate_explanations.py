"""The explanation-reliability study required by section 3 of the brief.

    python -m scripts.evaluate_explanations [--n 50] [--num-samples 5000]

Produces, from the saved artifacts only:
  experiments/explanation_results.csv   one row per evaluated observation
  experiments/explanation_summary.json  summary statistics for 30 and for 50
  experiments/case_analysis.json        the three representative cases
  experiments/seed_stability.csv/.json  the five-seed LIME experiment
  reports/figures/...                   the matching figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                          # noqa: E402

from src import config                                        # noqa: E402
from src.explainability import build_lime_explainer           # noqa: E402
from src.explanation_evaluation import (                      # noqa: E402
    evaluate_explanations, save_json, seed_stability,
    select_evaluation_sample, select_representative_cases, summarise_subsets,
    write_case_figures, write_explanation_figures,
)
from src.plain_language import summarise_reliability          # noqa: E402
from src.pipeline import prepare_data                         # noqa: E402
from src.prediction import load_bundle                        # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--n", type=int, default=config.EXPLANATION_SAMPLE_SIZE)
    parser.add_argument("--subset", type=int, default=config.EXPLANATION_SUBSET_SIZE)
    parser.add_argument("--num-samples", type=int, default=config.LIME_NUM_SAMPLES)
    parser.add_argument("--seed-case", type=int, default=None,
                        help="row index for the five-seed experiment (default: "
                             "the lowest-fidelity case, where seed sensitivity "
                             "matters most)")
    args = parser.parse_args(argv)

    config.ensure_directories()
    print("Loading saved artifacts")
    bundle = load_bundle(verbose=True)

    print("Rebuilding the identical held-out split")
    data = prepare_data(args.data_path, features=bundle.feature_names, verbose=False)
    X_test, y_test = data["X_test"], data["y_test"]
    print(f"  test rows: {len(X_test)}")

    sample = select_evaluation_sample(X_test, args.n)
    labels = y_test.loc[sample.index]
    print(f"\nExplaining {len(sample)} randomly selected held-out observations "
          f"(seed {config.RANDOM_SEED}, {args.num_samples} LIME perturbations each)")
    frame, details = evaluate_explanations(
        bundle.explainer, sample, labels, num_samples=args.num_samples
    )
    results_path = config.EXPERIMENTS_DIR / "explanation_results.csv"
    frame.to_csv(results_path, index=False)
    save_json(details, config.EXPERIMENTS_DIR / "explanation_details.json")

    summary = summarise_subsets(frame, args.subset)
    key_all = f"all_{len(frame)}"
    summary["plain_language"] = {
        f"first_{min(args.subset, len(frame))}": summarise_reliability(
            summary[f"first_{min(args.subset, len(frame))}"],
            min(args.subset, len(frame))),
        key_all: summarise_reliability(summary[key_all], len(frame)),
    }
    summary["settings"] = {
        "sample_seed": config.RANDOM_SEED,
        "lime_num_samples": args.num_samples,
        "lime_seed": config.RANDOM_SEED,
        "shap_engine": bundle.explainer.shap_engine.name,
        "model": bundle.metadata.get("model_name"),
        "explained_scale": "probability of default (class 1)",
    }
    save_json(summary, config.EXPERIMENTS_DIR / "explanation_summary.json")

    print("\nSummary over all evaluated observations")
    stats = summary[key_all]
    for column in ("lime_fidelity_r2", "lime_local_prediction_error",
                   "shap_absolute_reconstruction_error", "top3_agreement",
                   "directional_agreement"):
        values = stats[column]
        if values["mean"] is None:
            print(f"  {column:40s} not applicable for any observation")
        else:
            print(f"  {column:40s} mean {values['mean']:.4g}  "
                  f"median {values['median']:.4g}  "
                  f"min {values['min']:.4g}  max {values['max']:.4g}")
    print(f"  directional agreement not applicable for "
          f"{stats['directional_not_applicable']} observation(s)")

    print("\nSelecting the three representative cases")
    cases = select_representative_cases(frame, details)
    for name, case in cases.items():
        flag = "" if case["criterion_met_exactly"] else "  (nearest observed case)"
        print(f"  {name:34s} row {case['row_index']:>6}  "
              f"R2 = {case['lime_fidelity_r2']:.3f}  "
              f"agreement = {case['top3_agreement']:.2f}{flag}")
    save_json(cases, config.EXPERIMENTS_DIR / "case_analysis.json")

    if args.seed_case is not None:
        seed_row = int(args.seed_case)
        seed_choice = "chosen on the command line"
    else:
        seed_row = int(cases["low_fidelity"]["row_index"])
        seed_choice = ("the lowest-observed-fidelity case, where LIME's local fit "
                       "is weakest and seed sensitivity therefore matters most")
    print(f"\nFive-seed LIME stability experiment on row {seed_row}")
    observation = X_test.loc[[seed_row]]
    training = pd.read_csv(config.LIME_BACKGROUND_PATH)
    training = training.loc[:, bundle.feature_names].astype(float)

    def build_for_seed(seed: int):
        return build_lime_explainer(training, seed, bundle.feature_names)

    seed_frame, seed_summary = seed_stability(
        build_for_seed, bundle.explainer, observation,
        seeds=config.LIME_SEEDS, num_samples=args.num_samples,
    )
    seed_frame.to_csv(config.EXPERIMENTS_DIR / "seed_stability.csv", index=False)
    seed_summary["row_index"] = seed_row
    seed_summary["selection"] = seed_choice
    seed_summary["observation"] = {k: float(v) for k, v in
                                   observation.iloc[0].items()}
    save_json(seed_summary, config.EXPERIMENTS_DIR / "seed_stability_summary.json")
    print(f"  mean pairwise top-{seed_summary['top_k']} overlap across "
          f"{seed_summary['n_pairs']} seed pairs: "
          f"{seed_summary['mean_pairwise_overlap']:.3f}")
    print(f"  features in the top-{seed_summary['top_k']} for every seed: "
          f"{seed_summary['always_in_top_k'] or 'none'}")

    print("\nRendering figures")
    figures = {**write_explanation_figures(frame), **write_case_figures(cases)}
    save_json({"figures": figures},
              config.EXPERIMENTS_DIR / "explanation_figures.json")
    print(f"  {len(figures)} figures written to {config.FIGURES_DIR}")
    print(f"\nResults: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

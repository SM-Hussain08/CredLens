"""Dataset audit and exploratory analysis.

    python -m scripts.run_eda [--data-path PATH]

Writes experiments/data_audit.json and the EDA figures in reports/figures/.
EDA that informs modelling decisions uses the training partition only; the test
partition is reserved for final evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402

from src import config, plotting                # noqa: E402
from src.pipeline import prepare_data           # noqa: E402


def eda_figures(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, str]:
    plotting.apply_style()
    import matplotlib.pyplot as plt

    paths: dict[str, str] = {}
    train = X_train.copy()
    train[config.TARGET] = y_train.to_numpy()

    # 1. target class distribution
    counts = y_train.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.bar(config.CLASS_NAMES, counts.to_numpy(), width=0.55, color=plotting.SERIES[0])
    for i, value in enumerate(counts.to_numpy()):
        ax.text(i, value, f"{value:,}\n({value / counts.sum():.1%})", ha="center",
                va="bottom", fontsize=8.5, color=plotting.TEXT_SECONDARY)
    ax.set_ylabel("Customers")
    ax.set_title("Target class distribution (training partition)")
    ax.set_ylim(0, counts.max() * 1.22)
    ax.grid(axis="x", visible=False)
    paths["target_distribution"] = str(
        plotting.save(fig, config.FIGURES_DIR / "eda_target_distribution.png"))

    # 2. credit limit by outcome
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    bins = np.histogram_bin_edges(train["LIMIT_BAL"], bins=30)
    for i, (label, name) in enumerate(zip([0, 1], config.CLASS_NAMES)):
        subset = train.loc[train[config.TARGET] == label, "LIMIT_BAL"]
        ax.hist(subset, bins=bins, histtype="step", linewidth=2.0,
                color=plotting.SERIES[i], label=f"{name} (n={len(subset):,})")
    ax.set_xlabel("Credit limit (NT$)")
    ax.set_ylabel("Customers")
    ax.set_title("Credit limit by outcome")
    ax.legend()
    ax.grid(axis="x", visible=False)
    paths["limit_bal"] = str(
        plotting.save(fig, config.FIGURES_DIR / "eda_credit_limit.png"))

    # 3. default rate by September repayment status
    grouped = train.groupby("PAY_0")[config.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.bar(grouped.index.astype(int).astype(str), grouped["mean"].to_numpy(),
           width=0.62, color=plotting.SERIES[0])
    ax.axhline(float(y_train.mean()), color=plotting.SERIES[1], linewidth=1.6,
               label=f"overall rate {y_train.mean():.3f}")
    for i, (rate, size) in enumerate(zip(grouped["mean"], grouped["size"])):
        ax.text(i, rate, f"{rate:.2f}\nn={size:,}", ha="center", va="bottom",
                fontsize=7.5, color=plotting.TEXT_SECONDARY)
    ax.set_xlabel("September repayment status code (PAY_0)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Default rate by repayment status")
    # Leave headroom above the tallest bar for its label.
    ax.set_ylim(0, float(grouped["mean"].max()) + 0.17)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    paths["default_rate_by_pay0"] = str(
        plotting.save(fig, config.FIGURES_DIR / "eda_default_rate_by_pay0.png"))

    # 4. six-month bill and payment medians
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    months = config.MONTH_LABELS[::-1]
    bills = [train[c].median() for c in config.BILL_FEATURES][::-1]
    payments = [train[c].median() for c in config.PAYMENT_FEATURES][::-1]
    ax.plot(months, bills, marker="o", color=plotting.SERIES[0], label="Median bill")
    ax.plot(months, payments, marker="o", color=plotting.SERIES[1],
            label="Median payment")
    ax.set_ylabel("NT$")
    ax.set_title("Median monthly bill and payment, April to September 2005")
    ax.legend()
    paths["monthly_trend"] = str(
        plotting.save(fig, config.FIGURES_DIR / "eda_monthly_trend.png"))

    # 5. correlation heatmap
    correlation = X_train.corr(numeric_only=True).to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.grid(False)
    shown = ax.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(X_train.columns)), X_train.columns, rotation=90,
                  fontsize=7)
    ax.set_yticks(range(len(X_train.columns)), X_train.columns, fontsize=7)
    ax.set_title("Correlation between the 19 financial predictors")
    fig.colorbar(shown, ax=ax, shrink=0.8, label="Pearson correlation")
    paths["correlation"] = str(
        plotting.save(fig, config.FIGURES_DIR / "eda_correlation.png"))

    # 6. payment amount distribution (log scale, zeros kept visible)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    values = train["PAY_AMT1"].to_numpy(dtype=float)
    ax.hist(np.log10(values + 1.0), bins=40, color=plotting.SERIES[0],
            edgecolor=plotting.SURFACE, linewidth=0.8)
    ax.set_xlabel("log10(September payment + 1), NT$")
    ax.set_ylabel("Customers")
    ax.set_title(f"September payment amounts "
                 f"({(values == 0).mean():.1%} of customers paid nothing)")
    ax.grid(axis="x", visible=False)
    paths["payment_distribution"] = str(
        plotting.save(fig, config.FIGURES_DIR / "eda_payment_distribution.png"))
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args(argv)

    config.ensure_directories()
    print("Loading and auditing the raw dataset")
    data = prepare_data(args.data_path)

    X_train, y_train = data["X_train"], data["y_train"]
    # Upper triangle only, so each pair is reported once.
    matrix = X_train.corr(numeric_only=True).abs().to_numpy(copy=True)
    matrix[np.tril_indices_from(matrix)] = np.nan
    pairs = []
    columns = list(X_train.columns)
    for row in range(len(columns)):
        for column in range(row + 1, len(columns)):
            pairs.append({"feature_a": columns[row], "feature_b": columns[column],
                          "abs_correlation": float(matrix[row, column])})
    strongest = (pd.DataFrame(pairs)
                 .sort_values("abs_correlation", ascending=False)
                 .head(10).reset_index(drop=True))

    target_correlation = (
        X_train.apply(lambda column: column.corr(y_train))
        .sort_values(key=abs, ascending=False)
    )

    print("Rendering EDA figures")
    figures = eda_figures(X_train, y_train)

    audit = {
        **data["audit"],
        "cleaning": data["clean_log"],
        "class_balance": data["class_balance"],
        "leakage_check": data["leakage_check"],
        "train_feature_summary": json.loads(
            X_train.describe().T.to_json(orient="index")
        ),
        "strongest_feature_pairs": strongest.to_dict(orient="records"),
        "feature_target_correlation": {
            k: float(v) for k, v in target_correlation.items()
        },
        "figures": figures,
        "feature_usefulness_note": (
            "All 19 financial predictors are retained. Monthly bill amounts are "
            "strongly correlated with one another, but each month is a distinct "
            "observation of the account and the tree models use them differently, "
            "so correlation alone was not treated as redundancy. The decision is "
            "revisited in the report using the tuned model's behaviour."
        ),
    }

    path = config.EXPERIMENTS_DIR / "data_audit.json"
    path.write_text(json.dumps(audit, indent=2, default=float), encoding="utf-8")
    print(f"\nAudit written to {path}")
    print(f"Figures written to {config.FIGURES_DIR}")
    print(f"Missing values: {audit['missing_values_total']}")
    print(f"Duplicate predictor profiles kept: "
          f"{audit['duplicate_predictor_profiles']}")
    print(f"Default rate: {audit['default_rate']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the whole pipeline in the right order.

    python -m scripts.run_all              full run
    python -m scripts.run_all --quick      smaller search and fewer cases

Each stage is a separate process, so a failure stops the run at the stage that
failed and the stages that already succeeded keep their outputs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config                                   # noqa: E402


def run(label: str, command: list[str]) -> float:
    print("\n" + "=" * 72)
    print(f"  {label}")
    print("=" * 72)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(config.ROOT))
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        print(f"\n{label} failed with exit code {completed.returncode}.")
        raise SystemExit(completed.returncode)
    print(f"\n  {label} finished in {elapsed:.0f}s")
    return elapsed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args(argv)

    python = sys.executable
    data_args = ["--data-path", args.data_path] if args.data_path else []
    started = time.perf_counter()

    run("Preflight environment check", [python, "-m", "scripts.preflight"])
    if not args.skip_download and not args.data_path:
        run("Download dataset", [python, "scripts/download_data.py"])
    run("EDA and dataset audit", [python, "-m", "scripts.run_eda", *data_args])

    train = [python, "-m", "scripts.train_models", "--n-jobs", str(args.n_jobs),
             *data_args]
    if args.quick:
        train.append("--quick")
    run("Train, tune, evaluate and save artifacts", train)

    run("Verify explainers against the saved artifacts",
        [python, "-m", "scripts.build_explainers"])

    evaluate = [python, "-m", "scripts.evaluate_explanations", *data_args]
    if args.quick:
        evaluate += ["--n", "10", "--subset", "5", "--num-samples", "1000"]
    run("Explanation reliability study", evaluate)

    if not args.skip_tests:
        run("Automated tests", [python, "-m", "pytest", "-q"])
    run("Build the report", [python, "-m", "scripts.build_report"])

    print("\n" + "=" * 72)
    print(f"  Pipeline complete in {time.perf_counter() - started:.0f}s")
    print("=" * 72)
    print("\nNext:")
    print("  python -m streamlit run app.py        test the app locally")
    print(f"  {config.REPORTS_DIR / 'CredLens_Report.md'}   the generated report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

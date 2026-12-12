"""Read the original UCI Excel file and check that it is the file we expect."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src import config

# Some copies of the file name the target column with dots instead of spaces.
TARGET_ALIASES = [
    "default payment next month",
    "default.payment.next.month",
    "default_payment_next_month",
    "Y",
]

EXPECTED_ROWS = 30000


def file_checksum(path: Path) -> str:
    """SHA256 of a file, so we can prove we all used the same raw data."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_target_name(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename whatever the target column is called to config.TARGET."""
    if config.TARGET in frame.columns:
        return frame
    for alias in TARGET_ALIASES:
        if alias in frame.columns:
            return frame.rename(columns={alias: config.TARGET})
    raise ValueError(
        f"Could not find the target column. Columns found: {list(frame.columns)}"
    )


def load_data(path: Path | None = None, validate: bool = True) -> pd.DataFrame:
    """Load the raw dataset.

    The UCI file has two header rows (X1, X2, ... then the real names), so we
    read with header=1. Returns ID + 23 predictors + target.
    """
    path = Path(path) if path is not None else config.RAW_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Run: python scripts/download_data.py"
        )

    suffix = path.suffix.lower()
    if suffix == ".xls":
        frame = pd.read_excel(path, header=1, engine="xlrd")
    elif suffix == ".xlsx":
        frame = pd.read_excel(path, header=1, engine="openpyxl")
    elif suffix in {".csv", ".gz"}:
        frame = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported raw data format: {suffix}")

    frame.columns = [str(col).strip() for col in frame.columns]
    frame = _normalise_target_name(frame)

    if validate:
        validate_raw_frame(frame)
    return frame


def validate_raw_frame(frame: pd.DataFrame) -> None:
    """Fail loudly if the file is not the dataset the project assumes."""
    missing = [c for c in config.FEATURES + [config.TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"Raw data is missing expected columns: {missing}")

    if len(frame) != EXPECTED_ROWS:
        # Not fatal - but we want it written down if it ever happens.
        print(f"WARNING: expected {EXPECTED_ROWS} rows, found {len(frame)}.")

    bad_target = sorted(set(frame[config.TARGET].unique()) - {0, 1})
    if bad_target:
        raise ValueError(f"Target contains unexpected values: {bad_target}")


def audit_raw_frame(frame: pd.DataFrame, path: Path | None = None) -> dict:
    """Collect the data-quality facts the report has to state.

    Returns plain Python types so the result can be dumped straight to JSON.
    """
    path = Path(path) if path is not None else config.RAW_FILE
    target_counts = frame[config.TARGET].value_counts().sort_index()

    repayment_codes = {}
    for col in config.REPAYMENT_FEATURES:
        counts = frame[col].value_counts().sort_index()
        repayment_codes[col] = {int(k): int(v) for k, v in counts.items()}

    negative_bills = {
        col: int((frame[col] < 0).sum()) for col in config.BILL_FEATURES
    }

    predictor_duplicates = int(frame.duplicated(subset=config.FEATURES).sum())
    full_row_duplicates = int(
        frame.duplicated(subset=config.FEATURES + [config.TARGET]).sum()
    )

    audit = {
        "raw_file": str(path),
        "sha256": file_checksum(path) if path.exists() else None,
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "columns": [str(c) for c in frame.columns],
        "n_model_features": len(config.FEATURES),
        "missing_values_total": int(frame.isna().sum().sum()),
        "missing_values_by_column": {
            str(k): int(v) for k, v in frame.isna().sum().items() if v > 0
        },
        "duplicate_ids": int(frame[config.ID_COLUMN].duplicated().sum())
        if config.ID_COLUMN in frame.columns else None,
        "duplicate_predictor_profiles": predictor_duplicates,
        "duplicate_profiles_including_target": full_row_duplicates,
        "target_counts": {int(k): int(v) for k, v in target_counts.items()},
        "default_rate": float(frame[config.TARGET].mean()),
        "repayment_code_counts": repayment_codes,
        "negative_bill_counts": negative_bills,
        "zero_payment_counts": {
            col: int((frame[col] == 0).sum()) for col in config.PAYMENT_FEATURES
        },
        "limit_bal_describe": {
            k: float(v) for k, v in frame["LIMIT_BAL"].describe().items()
        },
    }
    return audit

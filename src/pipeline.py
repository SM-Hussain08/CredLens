"""One place that turns the raw file into the exact same split for every script."""

from __future__ import annotations

from pathlib import Path

from src import config
from src.data_loader import audit_raw_frame, file_checksum, load_data
from src.preprocessing import (
    build_feature_matrix, check_no_leakage, class_balance, clean_frame,
    make_split, save_split_indices,
)


def prepare_data(data_path: Path | None = None, features: list[str] | None = None,
                 verbose: bool = True) -> dict:
    """Load -> audit -> clean -> split. Deterministic given config.RANDOM_SEED."""
    path = Path(data_path) if data_path else config.RAW_FILE
    frame = load_data(path)
    audit = audit_raw_frame(frame, path)
    cleaned, clean_log = clean_frame(frame)
    X, y = build_feature_matrix(cleaned, features)
    X_train, X_test, y_train, y_test = make_split(X, y)

    checksum = file_checksum(path) if path.exists() else None
    save_split_indices(X_train, X_test, checksum)
    leakage = check_no_leakage(X_train, X_test)

    if verbose:
        print(f"  rows: {len(frame)} raw -> {len(cleaned)} cleaned")
        print(f"  features: {X.shape[1]}  |  train {len(X_train)}  test {len(X_test)}")
        print(f"  default rate: train {y_train.mean():.4f}  test {y_test.mean():.4f}")
        print(f"  split overlap by index: {leakage['shared_index_count']}")

    return {
        "raw": frame,
        "cleaned": cleaned,
        "audit": audit,
        "clean_log": clean_log,
        "X": X, "y": y,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "checksum": checksum,
        "leakage_check": leakage,
        "class_balance": {
            "all": class_balance(y),
            "train": class_balance(y_train),
            "test": class_balance(y_test),
        },
        "data_path": str(path),
    }

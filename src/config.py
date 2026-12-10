# Keep shared paths and feature names here so both of us use the same settings.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "credit_card_default.xls"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
RANDOM_SEED = 42
TEST_SIZE = 0.2
TARGET = "default payment next month"
FEATURES = ["LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
FEATURES += [f"BILL_AMT{i}" for i in range(1, 7)]
FEATURES += [f"PAY_AMT{i}" for i in range(1, 7)]

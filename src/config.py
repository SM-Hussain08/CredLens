"""Shared project configuration: paths, seeds, feature order and target name.

Everything that more than one module needs to agree on lives here, so that the
notebooks, the training scripts and the Streamlit app all use exactly the same
feature order and the same random seed.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
# All paths are project-relative so the code works on Windows, Linux and on
# Streamlit Community Cloud without editing anything.
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIGS_DIR = ROOT / "configs"

RAW_FILE = RAW_DIR / "credit_card_default.xls"

# ---------------------------------------------------------------- randomness
# One seed for everything that can be seeded. Changing this changes the split,
# the CV folds, the tuning search and the LIME perturbations.
RANDOM_SEED = 42

# ---------------------------------------------------------------- the data
TARGET = "default payment next month"
ID_COLUMN = "ID"

# The four demographic columns are kept in the raw data but excluded from the
# primary model (see report section on feature selection). They are still
# available for the optional demographic-ablation experiment.
DEMOGRAPHIC_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

# The 19 financial predictors, in the one canonical order used everywhere.
# Note: the September repayment status column is PAY_0, not PAY_1 - this is a
# known quirk of the UCI file.
CREDIT_LIMIT_FEATURES = ["LIMIT_BAL"]
REPAYMENT_FEATURES = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_FEATURES = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT_FEATURES = [f"PAY_AMT{i}" for i in range(1, 7)]

FEATURES = CREDIT_LIMIT_FEATURES + REPAYMENT_FEATURES + BILL_FEATURES + PAYMENT_FEATURES
ALL_FEATURES = FEATURES + DEMOGRAPHIC_COLUMNS  # used only by the ablation study

# Month labels, newest first. BILL_AMT1 / PAY_AMT1 / PAY_0 are September 2005.
MONTH_LABELS = ["September", "August", "July", "June", "May", "April"]

# Repayment-status codes actually observed in the UCI file. The provider only
# documents -1 and 1..9; -2 and 0 appear in the data but are undocumented, so we
# label them cautiously and say so in the report instead of inventing meanings.
REPAYMENT_CODE_LABELS = {
    -2: "-2 : no consumption / no balance (code undocumented)",
    -1: "-1 : paid in full",
    0: "0 : revolving credit, no delay recorded (code undocumented)",
    1: "1 : payment delayed 1 month",
    2: "2 : payment delayed 2 months",
    3: "3 : payment delayed 3 months",
    4: "4 : payment delayed 4 months",
    5: "5 : payment delayed 5 months",
    6: "6 : payment delayed 6 months",
    7: "7 : payment delayed 7 months",
    8: "8 : payment delayed 8 months",
    9: "9 : payment delayed 9 months or more",
}
VALID_REPAYMENT_CODES = sorted(REPAYMENT_CODE_LABELS)

CLASS_NAMES = ["No Default", "Default"]
POSITIVE_CLASS = 1  # "will default next month"

# ---------------------------------------------------------------- modelling
TEST_SIZE = 0.2
CV_FOLDS = 5
DECISION_THRESHOLD = 0.5  # frozen before test evaluation; see configs/model_config.yaml

# ---------------------------------------------------------------- explanations
LIME_NUM_SAMPLES = 5000
LIME_SEEDS = [42, 7, 21, 100, 2026]
SHAP_BACKGROUND_SIZE = 100
EXPLANATION_SAMPLE_SIZE = 50      # brief section 5 asks for 50
EXPLANATION_SUBSET_SIZE = 30      # brief section 3 asks for 30 -> reported separately
TOP_K = 3

# ---------------------------------------------------------------- artifacts
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
BASELINE_MODEL_PATH = ARTIFACTS_DIR / "baseline_model.joblib"
LIME_EXPLAINER_PATH = ARTIFACTS_DIR / "lime_explainer.pkl"
SHAP_EXPLAINER_PATH = ARTIFACTS_DIR / "shap_explainer.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
# LIME needs training-data statistics. We save them so the explainer can be
# rebuilt in a fresh process if the pickle is not loadable across versions.
LIME_BACKGROUND_PATH = ARTIFACTS_DIR / "lime_training_data.csv.gz"
SHAP_BACKGROUND_PATH = ARTIFACTS_DIR / "shap_background.csv"
SPLIT_INDEX_PATH = ARTIFACTS_DIR / "split_indices.json"


def ensure_directories() -> None:
    """Create the output folders if they do not exist yet."""
    for folder in (
        RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, EXPERIMENTS_DIR,
        REPORTS_DIR, FIGURES_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def feature_display_name(feature: str) -> str:
    """Human-readable label for a feature, used in the app and in plots."""
    if feature == "LIMIT_BAL":
        return "Credit limit"
    if feature in REPAYMENT_FEATURES:
        month = MONTH_LABELS[REPAYMENT_FEATURES.index(feature)]
        return f"Repayment status ({month})"
    if feature in BILL_FEATURES:
        month = MONTH_LABELS[BILL_FEATURES.index(feature)]
        return f"Bill amount ({month})"
    if feature in PAYMENT_FEATURES:
        month = MONTH_LABELS[PAYMENT_FEATURES.index(feature)]
        return f"Payment amount ({month})"
    return feature

# This file reads the original UCI Excel file.
# Keep raw data unchanged so we can reproduce our results later.
import pandas as pd
from .config import RAW_DATA, FEATURES, TARGET


def load_data():
    df = pd.read_excel(RAW_DATA, header=1, engine="xlrd")
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df

# TODO: Audit data types, missing values, duplicates and unexpected codes before modeling.

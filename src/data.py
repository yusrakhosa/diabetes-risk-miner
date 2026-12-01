"""Data loading, cleaning and splitting. Owner: Yusra.

Everyone imports from here so that all of us use the SAME cleaned data and the SAME splits:

    from src.data import load_clean, get_task_splits
    X_train, X_test, y_train, y_test = get_task_splits("q1")

Data source: CDC Diabetes Health Indicators (UCI id 891) via `ucimlrepo`. The first call downloads it and
caches a CSV in data/ (git-ignored). If you already have the Kaggle CSV
`diabetes_binary_health_indicators_BRFSS2015.csv`, put it in data/ and no download is needed.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import ALL_COLUMNS, FEATURE_SCHEMA, FEATURES, TARGET

SEED = 42
UCI_ID = 891
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
KAGGLE_CSV = DATA_DIR / "diabetes_binary_health_indicators_BRFSS2015.csv"
CACHE_CSV = DATA_DIR / "cdc_diabetes_health_indicators.csv"

# ---- Task definitions (agree on these as a team; change here and everyone follows) -------------------------
# Q1: predict diabetes from all 21 indicators.
# Q2: unsupervised clustering on the 21 indicators (target excluded; compared with it afterwards).
# Q3: predict a complication. Default target = heart disease / attack. Other complication (Stroke) is removed
#     from the features so one complication does not "explain" the other. Diabetes status stays as a baseline
#     predictor. "q3_poor_health" is the alternative target (GenHlth >= 4) and drops the related health columns.
TASKS = {
    "q1": {"target": TARGET, "drop": []},
    "q3": {"target": "HeartDiseaseorAttack", "drop": ["Stroke"]},
    "q3_poor_health": {"target": "PoorGenHlth", "drop": ["GenHlth", "PhysHlth", "MentHlth", "DiffWalk"]},
}


def load_raw() -> pd.DataFrame:
    """Raw data exactly as provided (no cleaning). Downloads once, then reads the local cache."""
    for path in (KAGGLE_CSV, CACHE_CSV):
        if path.exists():
            return pd.read_csv(path)
    from ucimlrepo import fetch_ucirepo  # imported lazily so offline use works once cached

    ds = fetch_ucirepo(id=UCI_ID)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(CACHE_CSV, index=False)
    return df


def cleaning_report(df_raw: pd.DataFrame) -> dict:
    """Numbers for the report's data-quality section."""
    missing_cols = [c for c in ALL_COLUMNS if c not in df_raw.columns]
    rep = {"rows": len(df_raw), "columns": df_raw.shape[1], "missing_columns": missing_cols,
           "missing_values": int(df_raw.isna().sum().sum()),
           "duplicate_rows": int(df_raw.duplicated().sum())}
    rep["duplicate_pct"] = round(100 * rep["duplicate_rows"] / max(len(df_raw), 1), 2)
    oor = {}
    for col, spec in FEATURE_SCHEMA.items():
        if col in df_raw.columns:
            n = int(((df_raw[col] < spec["min"]) | (df_raw[col] > spec["max"])).sum())
            if n:
                oor[col] = n
    rep["out_of_range"] = oor
    rep["target_balance"] = df_raw[TARGET].value_counts(normalize=True).round(4).to_dict()
    return rep


def load_clean(drop_duplicates: bool = True) -> pd.DataFrame:
    """Cleaned data used by every notebook.

    * checks that all expected columns exist, drops rows with missing values,
    * drops rows outside the documented value ranges (see src/schema.py),
    * drops exact duplicate rows. Duplicates are removed BEFORE splitting, otherwise the same person can land in
      both train and test and inflate the scores (a form of leakage). Set drop_duplicates=False to keep them.
    """
    df = load_raw()
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    df = df[ALL_COLUMNS].dropna()
    for col, spec in FEATURE_SCHEMA.items():
        df = df[(df[col] >= spec["min"]) & (df[col] <= spec["max"])]
    df = df.astype({c: "int64" for c in ALL_COLUMNS if c != "BMI"})
    df["BMI"] = df["BMI"].astype(float)
    if drop_duplicates:
        df = df.drop_duplicates()
    return df.reset_index(drop=True)


def get_xy(target: str = TARGET, drop: list[str] | None = None, df: pd.DataFrame | None = None):
    """Return X, y for a target. `drop` removes extra columns from X (e.g. to avoid leakage)."""
    df = load_clean() if df is None else df
    drop = list(drop or [])
    if target == "PoorGenHlth":
        y = (df["GenHlth"] >= 4).astype(int).rename("PoorGenHlth")
        X = df.drop(columns=drop)
    else:
        y = df[target]
        X = df.drop(columns=[target] + drop)
    return X, y


def get_splits(target: str = TARGET, seed: int = SEED, test_size: float = 0.2,
               drop: list[str] | None = None, df: pd.DataFrame | None = None):
    """Stratified train/test split -> X_train, X_test, y_train, y_test."""
    X, y = get_xy(target, drop, df)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def get_task_xy(task: str, df: pd.DataFrame | None = None):
    t = TASKS[task]
    return get_xy(t["target"], t["drop"], df)


def get_task_splits(task: str, seed: int = SEED, test_size: float = 0.2, df: pd.DataFrame | None = None):
    t = TASKS[task]
    return get_splits(t["target"], seed, test_size, t["drop"], df)

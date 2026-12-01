"""Leakage audit helpers. Owner: Yusra.

Leakage = information in the features that would NOT be available when the model is used, or that duplicates the
target. Checks here are automatic red flags + a written audit table that goes into the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import TASKS, get_task_xy, load_clean
from src.schema import FEATURES

# Written reasoning for each feature (edit if the team changes a decision).
AUDIT_NOTES = {
    "q1": "All 21 survey indicators are self-reported and can be asked at screening time. HeartDiseaseorAttack/Stroke "
          "are co-morbidities (not outcomes of diabetes in the same survey wave), so they are kept as predictors but "
          "this is documented as a limitation: associations are not causal and time order is unknown.",
    "q2": "Clustering is unsupervised: the diabetes label is excluded from the clustering input and only used afterwards "
          "to describe the clusters.",
    "q3": "Target = HeartDiseaseorAttack. The target column is removed from X. Stroke (another complication) is removed "
          "so one complication does not explain another. Diabetes status is kept as a baseline predictor. Note the survey "
          "is cross-sectional, so 'prediction' means 'association at the same time point'.",
    "q3_poor_health": "Target = GenHlth >= 4. GenHlth, PhysHlth, MentHlth and DiffWalk are removed because they measure "
                      "the same thing as the target.",
}


def audit_table(task: str) -> pd.DataFrame:
    X, y = get_task_xy(task)
    rows = []
    for c in FEATURES + ["Diabetes_binary"]:
        rows.append({"feature": c, "used_as_input": c in X.columns})
    t = pd.DataFrame(rows)
    t["note"] = np.where(t.used_as_input, "kept", "removed (target or related to target)")
    return t


def single_feature_auc(task: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """AUC of each feature used alone. Anything > ~0.85 for a survey indicator is suspicious (possible leak)."""
    X, y = get_task_xy(task, load_clean() if df is None else df)
    rows = []
    for c in X.columns:
        a = roc_auc_score(y, X[c])
        rows.append({"feature": c, "auc_alone": max(a, 1 - a)})
    return pd.DataFrame(rows).sort_values("auc_alone", ascending=False).reset_index(drop=True)


def train_test_overlap(task: str, df: pd.DataFrame | None = None) -> dict:
    """How many TEST rows have an identical twin (all features) in TRAIN? High numbers = duplicate leakage.
    With drop_duplicates=True (default) this should be 0."""
    from src.data import get_task_splits
    X_tr, X_te, _, _ = get_task_splits(task, df=df)
    merged = X_te.merge(X_tr.drop_duplicates(), how="inner", on=list(X_te.columns))
    return {"test_rows": len(X_te), "test_rows_with_train_twin": int(len(merged)),
            "pct": round(100 * len(merged) / len(X_te), 2)}


def run_all_checks(task: str) -> dict:
    df = load_clean()
    X, y = get_task_xy(task, df)
    auc = single_feature_auc(task, df)
    return {"task": task, "target": TASKS[task]["target"], "n_features": X.shape[1],
            "target_in_features": TASKS[task]["target"] in X.columns,
            "max_single_feature_auc": float(auc.auc_alone.iloc[0]), "top_feature": auc.feature.iloc[0],
            "suspicious_features(auc>0.85)": auc.loc[auc.auc_alone > 0.85, "feature"].tolist(),
            "train_test_overlap": train_test_overlap(task, df), "reasoning": AUDIT_NOTES.get(task, "")}

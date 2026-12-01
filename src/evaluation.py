"""Shared evaluation helpers so all three of us report metrics the same way. Owner: Yusra.

Metrics for imbalanced classification: macro-F1, ROC-AUC, PR-AUC (average precision). Accuracy is NOT reported
as the headline number because ~86% of people are non-diabetic (a model that always says "no" scores 86%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

SEED = 42
SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def majority_baseline():
    return DummyClassifier(strategy="prior")


def cv_evaluate(model, X, y, n_splits: int = 5, seed: int = SEED, n_jobs: int = -1) -> dict:
    """Stratified k-fold CV. Returns mean and std of macro-F1, ROC-AUC and PR-AUC.
    Pass a sklearn Pipeline so scaling/encoding is fitted inside each training fold (no leakage)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    res = cross_validate(clone(model), X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
    out = {}
    for k in SCORING:
        vals = res[f"test_{k}"]
        out[f"{k}_mean"], out[f"{k}_std"] = float(vals.mean()), float(vals.std())
    out["fit_time_s"] = float(res["fit_time"].mean())
    return out


def predict_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def holdout_evaluate(model, X_train, y_train, X_test, y_test, threshold: float = 0.5, fit: bool = True) -> dict:
    """Fit on train (optional) and evaluate ONCE on the held-out test set."""
    if fit:
        model = clone(model).fit(X_train, y_train)
    s = predict_scores(model, X_test)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
            "roc_auc": float(roc_auc_score(y_test, s)),
            "pr_auc": float(average_precision_score(y_test, s)),
            "precision_pos": float(precision_score(y_test, pred, zero_division=0)),
            "recall_pos": float(recall_score(y_test, pred, zero_division=0)),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def best_threshold(y_true, scores, metric: str = "macro_f1", grid=None) -> float:
    """Pick the decision threshold on VALIDATION scores (never on the test set)."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    best_t, best_v = 0.5, -1.0
    for t in grid:
        pred = (scores >= t).astype(int)
        v = f1_score(y_true, pred, average="macro") if metric == "macro_f1" else recall_score(y_true, pred)
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return best_t


def results_table(results: dict) -> pd.DataFrame:
    """{'model name': cv_evaluate(...)} -> tidy table with 'mean ± std' columns."""
    rows = []
    for name, r in results.items():
        rows.append({"model": name,
                     "macro_F1": f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f}",
                     "ROC_AUC": f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f}",
                     "PR_AUC": f"{r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f}",
                     "fit_time_s": round(r["fit_time_s"], 1),
                     "_macro_f1_mean": r["macro_f1_mean"]})
    return pd.DataFrame(rows).sort_values("_macro_f1_mean", ascending=False).reset_index(drop=True)

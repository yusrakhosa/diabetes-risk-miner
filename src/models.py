"""Q1 / Q3 modelling helpers. Owner: Zafeer.

All models are sklearn Pipelines, so scaling is fitted inside each training fold (no leakage).
Imbalance is handled with class weights (never by resampling before the split).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import SEED, best_threshold, cv_evaluate, majority_baseline, results_table

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # xgboost optional
    HAS_XGB = False

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "outputs" / "models"
FIG_DIR = ROOT / "figures" / "models"


def build_model(name: str, seed: int = SEED, pos_weight: float = 1.0):
    """name in: baseline, logreg, tree, rf, hgb, xgb. pos_weight = n_negative / n_positive (for xgb)."""
    if name == "baseline":
        return majority_baseline()
    if name == "logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))])
    if name == "tree":
        return Pipeline([("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                                        class_weight="balanced", random_state=seed))])
    if name == "rf":  # depth/leaf limits keep the saved .joblib small enough for GitHub + Streamlit Cloud
        return Pipeline([("clf", RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=20,
                                                        class_weight="balanced_subsample", n_jobs=-1,
                                                        random_state=seed))])
    if name == "hgb":
        return Pipeline([("clf", HistGradientBoostingClassifier(class_weight="balanced", max_iter=200,
                                                                learning_rate=0.08, random_state=seed))])
    if name == "xgb":
        if not HAS_XGB:
            raise ImportError("xgboost not installed: pip install xgboost")
        return Pipeline([("clf", XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.08,
                                               subsample=0.8, colsample_bytree=0.8,
                                               scale_pos_weight=pos_weight, eval_metric="logloss",
                                               tree_method="hist", n_jobs=-1, random_state=seed))])
    raise ValueError(name)


SEARCH_SPACES = {
    "logreg": {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "tree": {"clf__max_depth": [3, 4, 5, 6, 8, 10], "clf__min_samples_leaf": [20, 50, 100, 200]},
    "rf": {"clf__n_estimators": [100, 150, 200], "clf__max_depth": [8, 10, 12, 16],
           "clf__min_samples_leaf": [10, 20, 50]},
    "hgb": {"clf__learning_rate": [0.03, 0.05, 0.08, 0.12], "clf__max_depth": [None, 4, 6, 8],
            "clf__max_iter": [150, 250, 350], "clf__min_samples_leaf": [20, 50, 100]},
    "xgb": {"clf__max_depth": [3, 4, 5, 6], "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
            "clf__n_estimators": [150, 250, 350], "clf__subsample": [0.7, 0.85, 1.0]},
}


def default_candidates(task: str) -> list[str]:
    names = ["baseline", "logreg", "tree", "rf", "hgb"] if task != "q1" else ["baseline", "logreg", "rf", "hgb"]
    if HAS_XGB:
        names.append("xgb")
    return names


def compare_models(X, y, names, n_splits: int = 5, seed: int = SEED, verbose: bool = True):
    """CV every model with the shared evaluator. Returns (raw dict, tidy table)."""
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    results = {}
    for n in names:
        t = time.time()
        results[n] = cv_evaluate(build_model(n, seed, pos_weight), X, y, n_splits=n_splits, seed=seed)
        if verbose:
            r = results[n]
            print(f"{n:9s} macroF1={r['macro_f1_mean']:.3f} ROC-AUC={r['roc_auc_mean']:.3f} "
                  f"PR-AUC={r['pr_auc_mean']:.3f} ({time.time() - t:.0f}s)")
    return results, results_table(results)


def tune_model(name: str, X, y, n_iter: int = 8, cv: int = 3, scoring: str = "average_precision", seed: int = SEED):
    """RandomizedSearchCV on TRAINING data only. Returns (best fitted pipeline, best_params, best_cv_score)."""
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    base = build_model(name, seed, pos_weight)
    if name not in SEARCH_SPACES:
        return base.fit(X, y), {}, None
    n_iter = min(n_iter, int(np.prod([len(v) for v in SEARCH_SPACES[name].values()])))
    rs = RandomizedSearchCV(base, SEARCH_SPACES[name], n_iter=n_iter, scoring=scoring,
                            cv=StratifiedKFold(cv, shuffle=True, random_state=seed),
                            random_state=seed, n_jobs=-1, refit=True)
    rs.fit(X, y)
    params = {k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in rs.best_params_.items()}
    return rs.best_estimator_, params, float(rs.best_score_)


def pick_threshold(model, X_train, y_train, cv: int = 3, metric: str = "macro_f1", seed: int = SEED) -> float:
    """Choose the decision threshold from out-of-fold predictions on the TRAIN set (test set stays untouched)."""
    oof = cross_val_predict(clone(model), X_train, y_train, cv=StratifiedKFold(cv, shuffle=True, random_state=seed),
                            method="predict_proba", n_jobs=-1)[:, 1]
    return best_threshold(y_train.values, oof, metric)


def permutation_importance_df(model, X, y, n_repeats: int = 5, sample: int = 20000, seed: int = SEED,
                              scoring: str = "average_precision") -> pd.DataFrame:
    """Permutation importance on a sample of held-out data. Importance != causation."""
    if len(X) > sample:
        idx = X.sample(sample, random_state=seed).index
        X, y = X.loc[idx], y.loc[idx]
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=seed, scoring=scoring, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def predict_example(model, row: dict, feature_order: list[str]) -> float:
    """Risk score for one person. `row` = {feature: value}. Column order must match training."""
    X = pd.DataFrame([row])[feature_order]
    return float(model.predict_proba(X)[:, 1][0])


# ------------------------------------------------------------------ plots
def plot_comparison(table: pd.DataFrame, results: dict, title: str, path=None):
    import matplotlib.pyplot as plt
    names = [n for n in table["model"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.27
    x = np.arange(len(names))
    for i, (k, lab) in enumerate([("macro_f1", "macro-F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]):
        ax.bar(x + (i - 1) * w, [results[n][f"{k}_mean"] for n in names], w,
               yerr=[results[n][f"{k}_std"] for n in names], label=lab, capsize=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_test_curves(model, X_test, y_test, title: str, path=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax[0])
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax[1])
    ax[0].set_title("ROC")
    ax[1].set_title("Precision-Recall")
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_importance(imp: pd.DataFrame, title: str, top: int = 15, path=None):
    import matplotlib.pyplot as plt
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance"], xerr=d.get("std"))
    ax.set_title(title)
    ax.set_xlabel("Permutation importance (drop in PR-AUC)")
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


def plot_confusion(conf: dict, title: str, path=None):
    import matplotlib.pyplot as plt
    m = np.array([[conf["tn"], conf["fp"]], [conf["fn"], conf["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:,}", ha="center", va="center")
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    ax.set_title(title)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig

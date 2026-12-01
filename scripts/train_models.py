"""Train, tune, evaluate and save the Q1 and Q3 models. Owner: Zafeer.

    python -m scripts.train_models                 # full run (takes a while on the full data)
    python -m scripts.train_models --fast          # quick smoke run on a 40k sample, light tuning
    python -m scripts.train_models --tasks q1      # only Q1
    python -m scripts.train_models --models logreg hgb   # restrict candidate models

Outputs (all under outputs/ and figures/models/; the Streamlit app loads these, it never retrains):
    outputs/models/q1_model.joblib, q3_model.joblib, metrics.json, best_params.json,
    feature_importance_q1.csv, feature_importance_q3.csv, cv_results_q1.csv, cv_results_q3.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib

from src.data import TASKS, get_task_xy, load_clean
from src.evaluation import SEED, holdout_evaluate
from src.models import (FIG_DIR, MODEL_DIR, compare_models, default_candidates, permutation_importance_df,
                        pick_threshold, plot_comparison, plot_confusion, plot_importance, plot_test_curves,
                        tune_model)
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["q1", "q3"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--fast", action="store_true", help="40k sample, 3-fold CV, 3 tuning iterations")
    ap.add_argument("--sample", type=int, default=None, help="use a stratified sample of N rows")
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--no-tune", action="store_true")
    a = ap.parse_args()
    sample = a.sample or (40000 if a.fast else None)
    n_splits, n_iter = (3, 3) if a.fast else (5, a.n_iter)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    metrics, best_params = {}, {}

    for task in a.tasks:
        print(f"\n===== {task.upper()}  target={TASKS[task]['target']} =====")
        X, y = get_task_xy(task, df)
        if sample and len(X) > sample:
            X, _, y, _ = train_test_split(X, y, train_size=sample, stratify=y, random_state=SEED)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        print(f"train={len(X_tr):,} test={len(X_te):,} positive rate={y.mean():.3f}")

        names = a.models or default_candidates(task)
        results, table = compare_models(X_tr, y_tr, names, n_splits=n_splits)
        table.drop(columns="_macro_f1_mean").to_csv(MODEL_DIR / f"cv_results_{task[:2]}.csv", index=False)
        plot_comparison(table, results, f"{task.upper()}: 5-fold CV on training data"
                        if n_splits == 5 else f"{task.upper()}: {n_splits}-fold CV", FIG_DIR / f"{task}_model_comparison.png")
        print(table.drop(columns="_macro_f1_mean").to_string(index=False))

        best = max((n for n in results if n != "baseline"), key=lambda n: results[n]["pr_auc_mean"])
        print(f"best model by CV PR-AUC (threshold-independent): {best}")
        if a.no_tune:
            from src.models import build_model
            final, params = build_model(best).fit(X_tr, y_tr), {}
        else:
            final, params, cv_score = tune_model(best, X_tr, y_tr, n_iter=n_iter, cv=3)
            print(f"tuned {best}: CV PR-AUC={cv_score}, params={params}")
        thr = pick_threshold(final, X_tr, y_tr, cv=3)
        test = holdout_evaluate(final, X_tr, y_tr, X_te, y_te, threshold=thr, fit=False)  # test set used ONCE
        print(f"threshold={thr:.2f}  TEST: {json.dumps({k: v for k, v in test.items() if k != 'confusion'})}")

        imp = permutation_importance_df(final, X_te, y_te)
        imp.to_csv(MODEL_DIR / f"feature_importance_{task[:2]}.csv", index=False)
        plot_importance(imp, f"{task.upper()} - top features", path=FIG_DIR / f"{task}_importance.png")
        plot_test_curves(final, X_te, y_te, f"{task.upper()} test curves", FIG_DIR / f"{task}_test_curves.png")
        plot_confusion(test["confusion"], f"{task.upper()} test confusion", FIG_DIR / f"{task}_confusion.png")

        out = MODEL_DIR / f"{task[:2]}_model.joblib"
        joblib.dump({"model": final, "features": list(X.columns), "threshold": thr, "task": task,
                     "model_name": best}, out, compress=3)
        mb = out.stat().st_size / 1e6
        print(f"saved {out.name} ({mb:.1f} MB)" + ("  WARNING: >90 MB, GitHub limit is 100 MB" if mb > 90 else ""))
        metrics[task] = {"target": TASKS[task]["target"], "model": best, "n_train": len(X_tr), "n_test": len(X_te),
                         "positive_rate": float(y.mean()), "cv_n_splits": n_splits, "test": test,
                         "baseline_cv": results["baseline"] if "baseline" in results else None,
                         "cv": {n: results[n] for n in results}, "sample_used": sample}
        best_params[task] = {"model": best, **params}

    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (MODEL_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2))
    print("\nDone. Commit outputs/models/* and figures/models/*.")


if __name__ == "__main__":
    main()

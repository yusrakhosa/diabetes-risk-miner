# Modelling — Q1 and Q3 (Zafeer) — fill the [brackets] with YOUR results

## Q1 — predicting diabetes
Setup: stratified 80/20 split (seed 42); 5-fold CV on the training set; class weights for imbalance; sklearn Pipelines (no leakage).
| Model | macro-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| Baseline (majority) | [ ] | [ ] | [ ] |
| Logistic Regression | [ ] | [ ] | [ ] |
| Random Forest | [ ] | [ ] | [ ] |
| HistGradientBoosting | [ ] | [ ] | [ ] |
| XGBoost | [ ] | [ ] | [ ] |
Best model selected by CV PR-AUC (threshold-independent): [model]; tuned with RandomizedSearchCV ([n_iter] iterations, params in `outputs/models/best_params.json`).
Decision threshold [x] chosen from out-of-fold training predictions. Held-out test (used once): macro-F1 [ ], ROC-AUC [ ], PR-AUC [ ], recall [ ], precision [ ].
Feature importance (permutation): top factors [ ] — importance is association, not causation.

## Q3 — predicting [target]
Target: [HeartDiseaseorAttack]; removed features: [Stroke]. Same protocol. Results table and test metrics: [ ]. Shallow decision tree rules: [paste 3–4 lines].

## Limitations & ethics
Modest predictive power; self-reported features; not clinically validated; probabilities are not calibrated (class weights inflate them) — the app shows a *risk score* relative to a screening threshold.

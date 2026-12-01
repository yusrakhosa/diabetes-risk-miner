# Zafeer Rajput — Modeling Lead (Q1 risk classification, Q3 complication prediction)

Branch prefix: `zafeer/…`
You own: `src/models.py`, `notebooks/B*`, `outputs/models/`, `figures/models/`, `reports/section_models.md`
Read `WORKFLOW.md` first. Use Yusra's `src/data.py` and `src/evaluation.py` — don't write your own splits or metrics.

## Phase 1 — M3 catch-up (finish by Mon 30 Nov)
**Q1 — Which factors best predict diabetes, and how accurately can we flag high-risk people?**
- [ ] `notebooks/B1_q1_classification.ipynb`: majority-class baseline → Logistic Regression → Random Forest → XGBoost (or LightGBM/GradientBoosting if XGBoost isn't installed). All inside an sklearn `Pipeline` so preprocessing is fit only on training folds.
- [ ] Use the imbalance strategy Yusra documents (class weights / `scale_pos_weight` as default). Do not oversample before splitting.
- [ ] Report **macro-F1, ROC-AUC, PR-AUC** (mean ± std over stratified 5-fold CV) in a comparison table + bar chart.
- [ ] Threshold tuning: with imbalance, 0.5 is rarely best. Pick a threshold on validation folds (not on test), report precision/recall at that threshold, and say whether recall is prioritised for screening.

**Q3 — Can we predict a secondary complication from baseline indicators?**
- [ ] Choose the target with the team and write it in the notebook header: e.g. `HeartDiseaseorAttack`, or `Stroke`, or poor general health (`GenHlth >= 4`). Pick one primary; a second as bonus only if time.
- [ ] `notebooks/B2_q3_complications.ipynb`: Decision Tree (interpretable baseline) → Random Forest → Gradient Boosting; stratified train/test split from `get_splits`.
- [ ] **Leakage check (strict)**: remove the target from features; review features that are near-duplicates of it (e.g. if target is poor GenHlth, drop or justify PhysHlth/MentHlth). Write the decision in a markdown cell. Run Yusra's audit notebook against your feature list.
- [ ] Metrics: macro-F1 and PR-AUC on the held-out test set, plus confusion matrix.

## Phase 2 — M4: Full evaluation (by Tue 1 Dec, 8 pm)
- [ ] **Hyperparameter tuning**: `RandomizedSearchCV` (stratified 5-fold, scoring = macro-F1 or average_precision) for the best Q1 model and best Q3 model. Keep the search spaces in `src/models.py` and the best params in `outputs/models/best_params.json`.
- [ ] Final test-set evaluation of tuned models — evaluate on the test set **once**, after tuning.
- [ ] **Feature importance**: permutation importance (primary) + model-native importance; SHAP summary plot if time allows. Save `outputs/models/feature_importance_q1.csv` and figures in `figures/models/`. Add a short interpretation: "Top 5 factors are … and they make sense because …", and caution that importance ≠ causation.
- [ ] **Save deliverables for Faizan's app** (he loads these, no retraining):
  - `outputs/models/q1_model.joblib` (full pipeline including preprocessing)
  - `outputs/models/q3_model.joblib`
  - `outputs/models/metrics.json` (final CV/test numbers for Q1 and Q3, with model names)
  - `outputs/models/feature_importance_q1.csv`
- [ ] Tell Faizan the exact input column order / dtype the models expect (match `outputs/feature_schema.json`) and add a tiny `predict_example()` in `src/models.py`.
- [ ] Write `reports/section_models.md`: methods, results table, threshold choice, importance interpretation, limitations.

## Phase 3 — Feature freeze (by Sun 13 Dec)
- [ ] Calibration: reliability curve + Brier score for Q1; apply `CalibratedClassifierCV` if the app shows probabilities (so "risk %" is meaningful).
- [ ] Error analysis: where does the model fail (age band, BMI band)? One figure + two sentences for the report.
- [ ] Model size check: saved models must load quickly on Streamlit Cloud (aim < 100 MB each; reduce `n_estimators` or depth if needed).
- [ ] 3-seed robustness run with Yusra.

## Phase 4 — Report & viva (by Fri 18 Dec)
- [ ] Finalise `reports/section_models.md`; check numbers match `metrics.json`.
- [ ] Prepare your slides (modelling results, importance, limitations).
- [ ] Viva prep: why macro-F1 not accuracy, why PR-AUC for imbalance, how you avoided leakage, why you tuned only on training folds, difference between importance and causation.

## Acceptance checklist
- [ ] Notebooks run top-to-bottom in fresh Colab; seed 42.
- [ ] Baseline is included in every results table.
- [ ] `q1_model.joblib` and `q3_model.joblib` load and predict from the app with a one-row example.
- [ ] Your commits appear under your own GitHub account.

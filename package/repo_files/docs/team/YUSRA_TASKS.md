# Yusra Khosa — Data & Evaluation Lead (+ Association Rules, Slides, Report compile)

Branch prefix: `yusra/…`
You own: `src/data.py`, `src/evaluation.py`, `notebooks/A*`, `figures/eda/`, `outputs/feature_schema.json`, `reports/section_data_eda.md`, `reports/final_report.*`, `reports/slides.*`
Read `WORKFLOW.md` first (timeline, git rules, integration contract).

Your work is the foundation: Zafeer and Faizan both import `src/data.py`. Deliver it first.

## Phase 1 — M3 catch-up (finish by Sun 29 Nov)
- [ ] **Turn notebook code into `src/data.py`.** Functions: `load_raw()` (ucimlrepo id 891), `load_clean()`, `get_xy(target)`, `get_splits(target, seed=42)` (stratified train/test, returns X_train, X_test, y_train, y_test).
- [ ] Cleaning decisions written down: duplicates (this dataset has many exact duplicates — decide keep/drop and justify), dtypes, range checks (BMI, ordinal columns like Age 1–13, Income 1–8, Education 1–6, GenHlth 1–5), missing values.
- [ ] **Class imbalance**: measure the ratio of the Diabetes target; implement options (class weights, stratified splits, optional SMOTE/undersampling **inside** CV folds only). Document the chosen default so Zafeer uses it.
- [ ] **`outputs/feature_schema.json`**: for each of the 21 features: name, readable label, type (binary/ordinal/numeric), min, max, mapping of codes to meaning. Faizan's app builds its input form from this.
- [ ] **`src/evaluation.py`**: `cv_evaluate(model, X, y, n_splits=5, seed=42)` returning macro-F1, ROC-AUC, PR-AUC (mean ± std); `holdout_evaluate(...)`; majority-class baseline helper.
- [ ] Update `notebooks/A1_load_and_overview.ipynb` to use `src/data.py` (no duplicated code).
- [ ] Open PR; ping Zafeer and Faizan on merge.

## Phase 2 — M4: Evaluation + leakage check (by Tue 1 Dec, 8 pm)
- [ ] **Leakage audit** (`notebooks/A2_leakage_audit.ipynb`): for Q1, Q2 and Q3 list every feature and confirm it would be known at prediction time. For Q3 specifically: the complication target (e.g. HeartDiseaseorAttack / Stroke / poor GenHlth) must be removed from features, and check closely related features (e.g. GenHlth ↔ PhysHlth/MentHlth) — keep or drop with a written reason. Check that scaling/encoding/resampling are fitted **only on training folds** (use sklearn `Pipeline`).
- [ ] Review Zafeer's and Faizan's notebooks against the audit; leave PR comments for any leakage you find.
- [ ] **Additional EDA for the report**: correlation heatmap (point-biserial/Spearman for ordinals), diabetes rate by age group / BMI band / income, class balance chart. Save to `figures/eda/`.
- [ ] Update `reports/section_data_eda.md`: data source, cleaning, imbalance handling, leakage audit, limitations (self-reported survey data, 2015 BRFSS, binary target).

## Phase 3 — Feature freeze / optional expert module (by Sun 13 Dec)
- [ ] **Association rules (optional expert module)**: `notebooks/A3_association_rules.ipynb`. Binarise indicators (HighBP, HighChol, Smoker, PhysActivity, obese BMI ≥ 30, age ≥ 55, etc.), run Apriori/FP-Growth (`mlxtend`), filter by support/confidence/lift, report the top 10 rules about diabetes with plain-English interpretation. Export `outputs/rules/top_rules.csv` — Faizan adds a "Rules" page to the app.
- [ ] Robustness check: re-run the Q1 comparison with 3 different seeds (coordinate with Zafeer) and report variation.
- [ ] README: fix repo-structure section to match reality, update milestone status table, contribution log.

## Phase 4 — Report & presentation (by Fri 18 Dec report, Sat 19 Dec rehearsal)
- [ ] Compile `reports/final_report.*` from the three section files: Intro/Problem → Data & EDA → Methods → Results (Q1, Q2, Q3) → App → Ethics & AI-use disclosure → Limitations → References/citation. Make numbers match `outputs/models/metrics.json` exactly.
- [ ] Slides (`reports/slides.*`): 10–12 slides, each member presents their own part. Suggested split: Yusra = problem, data, EDA, leakage; Zafeer = modelling results; Faizan = clusters + live demo; all = conclusions.
- [ ] Viva prep sheet: why CV vs holdout, why macro-F1, what leakage is and how we prevented it, imbalance handling, limitations.
- [ ] Final repo check on 20 Dec: fresh clone → follow README → everything runs.

## Acceptance checklist
- [ ] Other two members can `from src.data import get_splits` without errors.
- [ ] A reviewer can reproduce your numbers from a fresh Colab.
- [ ] Your commits appear under your own GitHub account.

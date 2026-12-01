# Team Workflow — Diabetes Risk Miner (DS311)

Team: **Yusra Khosa**, **Zafeer Rajput**, **Faizan Bukhari**
Dataset: CDC Diabetes Health Indicators (UCI id 891). Live app: https://diabetes-risk-miner.streamlit.app/

Personal task files (read yours first):
- `docs/team/YUSRA_TASKS.md`  — Data, preprocessing, EDA, leakage audit, association rules, slides
- `docs/team/ZAFEER_TASKS.md` — Q1 + Q3 modelling, tuning, feature importance, saved models
- `docs/team/FAIZAN_TASKS.md` — Q2 clustering + outliers, Streamlit app, deployment, demo

## 1. Timeline (lab dates from the course sheet + our internal deadlines)

| Lab milestone | Lab date | Our internal deadline | Status |
|---|---|---|---|
| M0 Proposal, Colab loading, repo | 14 Oct | done | ✅ |
| M1 Data quality & EDA | 21 Oct | done (report PDF in repo) | ✅ |
| M2 Transformations + first baseline | 28 Oct | verify it exists in repo | ⬜ check |
| Mid-sem exam | Week 9 | — | — |
| M3 Core complete, clustering/outliers running, app skeleton w/ 1 page | 18 Nov | **Sun 29 Nov** (catch-up if not complete) | ⬜ check |
| M4 Full evaluation (CV, metrics, leakage check) + app at public link | **2 Dec** | **Tue 1 Dec, 8 pm** | ⬜ |
| Feature freeze, polish, optional expert module, full demo dry-run | 16 Dec | Sun 13 Dec | ⬜ |
| Report + repo submitted, demos/viva/presentation I | 21–23 Dec | report final Fri 18 Dec; dry-run Sat 19 Dec | ⬜ |
| Demos/viva/presentation II | 28–30 Dec | — | ⬜ |

## 2. Ownership map (so nobody edits the same file)

| Area | Owner | Folders / files |
|---|---|---|
| Data loading, cleaning, splits, EDA, leakage audit, association rules | Yusra | `src/data.py`, `src/evaluation.py`, `notebooks/A*`, `figures/eda/`, `reports/section_data_eda.md` |
| Q1 risk classification, Q3 complication prediction | Zafeer | `src/models.py`, `notebooks/B*`, `outputs/models/`, `figures/models/`, `reports/section_models.md` |
| Q2 clustering + outliers, Streamlit app, deployment | Faizan | `src/clustering.py`, `notebooks/C*`, `app/`, `figures/clusters/`, `reports/section_clustering_app.md` |
| Final report compile, slides | Yusra (compile) — everyone writes their own section | `reports/final_report.*`, `reports/slides.*` |

Shared files (`README.md`, `requirements.txt`): small edits only, always via PR, pull before editing.

## 3. Integration contract (what each person hands to the others)

**Yusra provides (by Sun 29 Nov):**
- `src/data.py` with `load_raw()`, `load_clean()`, `get_xy(target)` and `get_splits(target, seed=42)`.
- `outputs/feature_schema.json` — feature names, types, min/max, human-readable labels, which are binary/ordinal/numeric.
- `src/evaluation.py` — shared CV helper (stratified 5-fold) and metric functions (macro-F1, ROC-AUC, PR-AUC) so everyone reports metrics the same way.

**Zafeer provides (by Mon 30 Nov):**
- `outputs/models/q1_model.joblib` and `q3_model.joblib` (each is a dict: `model`, `features`, `threshold`, `task`, `model_name`).
- `outputs/models/metrics.json` — final CV/test metrics for both.
- `outputs/models/feature_importance_q1.csv` (columns: `feature`, `importance`).

**Faizan provides (by Mon 30 Nov):**
- `outputs/clusters/scaler.joblib`, `pca.joblib`, `kmeans.joblib`, `outputs/clusters/cluster_profiles.csv`, `outputs/clusters/cluster_labels.csv` (cluster names + one-line description).
- Streamlit app that loads everything above from `outputs/` — it must not retrain anything at startup.

If a file is late, the app uses a clearly marked placeholder; never block each other — message the owner and agree a date.

## 4. Git rules

```bash
# one time
git clone https://github.com/yusrakhosa/diabetes-risk-miner.git
cd diabetes-risk-miner

# start any piece of work
git checkout main && git pull
git checkout -b <name>/<short-task>        # e.g. zafeer/q1-xgboost

# save work (small, frequent commits)
git add <only your files>
git commit -m "Q1: add XGBoost with 5-fold CV"
git push -u origin <name>/<short-task>
# then open a Pull Request into main; one teammate reviews and merges
```

Rules:
1. Never commit directly to `main`. Every merge is a PR reviewed by one other member.
2. Only touch files you own (table above). Need a change elsewhere? Ask the owner or open an Issue.
3. Commit messages start with the question or area: `EDA:`, `Q1:`, `Q2:`, `Q3:`, `App:`, `Report:`, `Fix:`.
4. Notebooks: **Restart & Run All** before committing; clear huge outputs. Fixed seed `42` everywhere.
5. Do not commit raw data or files over 50 MB (`.gitignore`). Data is fetched with `ucimlrepo` (id 891).
6. After every merge, add a line to the contribution log in `README.md` (date, name, what you did) — graders look at this.
7. Each member must have commits on their own account across the whole project (not one person pushing for all).

## 5. Weekly rhythm
- **Mon/Thu 15-min sync** (call or chat): what's done, what's blocked, next deadline.
- Use GitHub Issues: one issue per task checkbox in the personal files; assign to the owner.
- Day before each lab: everyone pulls `main`, runs the notebook/app from scratch once.

## 6. Definition of done (for M4 and final)
- [ ] Every notebook runs top-to-bottom in a fresh Colab with only `pip install -r requirements.txt`.
- [ ] Metrics reported with CV (Q1, Q2) or stratified split (Q3) — against a baseline, using correct metrics for imbalance.
- [ ] Leakage check documented (what was removed and why).
- [ ] App deployed at public link, works on a fresh browser, no retraining at startup.
- [ ] README structure matches the actual repo; contribution log is filled.
- [ ] AI-use / ethics disclosure is accurate.

## 7. Commands cheat-sheet (code is already written — you run it, check it, and write up the results)
```bash
pip install -r requirements.txt
python -m scripts.run_eda            # Yusra  -> figures/eda/*, outputs/data_quality_report.json
python -m scripts.make_rules         # Yusra  -> outputs/rules/top_rules.csv
python -m scripts.train_models       # Zafeer -> outputs/models/*, figures/models/*   (add --fast for a quick test)
python -m scripts.train_clusters     # Faizan -> outputs/clusters/*, figures/clusters/*  (add --fast for a quick test)
streamlit run app/streamlit_app.py   # Faizan -> the dashboard
```
Order: Yusra's base files are merged first (everything imports `src/data.py`), then Zafeer and Faizan run in parallel.
Notebooks A*/B*/C* explain each step and have **Observations** cells that you must fill in with what YOU see in YOUR results.

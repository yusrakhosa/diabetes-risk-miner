# Faizan Bukhari — Product & Deployment Lead (Q2 clustering + outliers, Streamlit app, demo)

Branch prefix: `faizan/…`
You own: `src/clustering.py`, `notebooks/C*`, `app/`, `figures/clusters/`, `outputs/clusters/`, `reports/section_clustering_app.md`
Read `WORKFLOW.md` first. Use Yusra's `src/data.py`; load Zafeer's models from `outputs/models/`.

## Phase 1 — M3 catch-up: clustering/outliers running + app skeleton (finish by Sun 29 Nov)
**Q2 — What patient health-profile clusters exist, and how do they differ by demographics?**
- [ ] `notebooks/C1_clustering.ipynb`: standardise (or leave binaries as-is and scale numeric/ordinal columns), then PCA/TruncatedSVD. Plot explained variance; choose the number of components (e.g. ≥ 80–90 % variance) and justify.
- [ ] K-Means for k = 2…10 on the PCA space: elbow (inertia) + silhouette (use a sample of ~10–20k rows for silhouette — full data is slow). Choose k and justify with both metrics and interpretability.
- [ ] **Comparison required by the project plan**: K-Means with PCA vs without PCA (same k range) — table of silhouette and runtime.
- [ ] Optional stability check: re-run with 5 seeds, report adjusted Rand index between runs.
- [ ] **Outlier work**: Isolation Forest (or LOF on a sample) in the PCA space; also distance-to-centroid outliers per cluster. Report % flagged, profile the outliers (how do they differ?), save `outputs/clusters/outliers.csv`.
- [ ] Save `outputs/clusters/pca.joblib`, `kmeans.joblib`, `cluster_labels.csv`.

**App skeleton (Streamlit)**
- [ ] `app/streamlit_app.py` with **one working page** (e.g. "Population overview": diabetes rate by age/BMI/income with filters). Use `st.cache_data` / `st.cache_resource`; no model training at startup.
- [ ] Confirm the live app https://diabetes-risk-miner.streamlit.app/ redeploys from `main` and that `requirements.txt` has pinned versions that install on Streamlit Cloud.

## Phase 2 — M4: App beta at a public link (by Tue 1 Dec, 8 pm)
- [ ] **Cluster profiles**: `outputs/clusters/cluster_profiles.csv` — per cluster: size %, diabetes rate, mean BMI, % HighBP/HighChol/Smoker/PhysActivity, age distribution, income band. Give each cluster a human name + one-line description (`cluster_labels.csv`), e.g. "Older, high-BP/cholesterol, low activity". Describe without implying causation.
- [ ] Figures: 2-D PCA scatter coloured by cluster (sample points), radar or heatmap of cluster profiles, diabetes rate by cluster. Save to `figures/clusters/`.
- [ ] **App pages** (multi-page via `app/pages/` or sidebar radio):
  1. Population overview (from skeleton)
  2. Risk estimator — form built from `outputs/feature_schema.json`; loads Zafeer's `q1_model.joblib`, shows risk probability, top contributing factors, and which cluster the profile falls in (PCA → KMeans)
  3. Patient clusters — profile table/radar, PCA scatter, cluster descriptions
  4. Model performance — table from `outputs/models/metrics.json`
- [ ] Add a visible disclaimer on every page: educational/exploratory tool, not medical advice, trained on self-reported survey data.
- [ ] Use temporary placeholder text where Zafeer's or Yusra's file isn't ready (clearly marked), replace as they merge.
- [ ] Deploy and verify the public link in a private/incognito window and on mobile. Share the link in the group chat.
- [ ] Write `reports/section_clustering_app.md`: methods, k choice, PCA vs no-PCA result, cluster descriptions, app architecture, deployment steps.

## Phase 3 — Feature freeze (by Sun 13 Dec)
- [ ] Polish: loading spinners, input validation (BMI range etc.), clear error messages, consistent colours, fast load (< 5 s). Add "Rules" page reading Yusra's `outputs/rules/top_rules.csv` if she delivers it.
- [ ] Add input-based "what-if" view (change one factor, show risk change) — only if time, and label as associative not causal.
- [ ] **Full demo dry-run** (8-minute script, timed): overview → estimate a risk → show cluster → performance → limitations. Have a backup: screenshots/screen recording in case Wi-Fi fails.
- [ ] Update `README.md` run instructions for the app (`streamlit run app/streamlit_app.py`) and the live link.

## Phase 4 — Submission & demo (report by Fri 18 Dec, rehearsal Sat 19 Dec)
- [ ] Finalise your report section; check cluster numbers match the notebook outputs.
- [ ] Your slides: clusters + live demo.
- [ ] Viva prep: why PCA before K-Means, how k was chosen, what silhouette means and its limits, what the outliers are, how the app avoids retraining, how it is deployed.
- [ ] Fresh-clone test with Yusra on 20 Dec: clone → install → run app locally.

## Acceptance checklist
- [ ] App loads in under 5 s from the public link, all pages work.
- [ ] No training happens inside the app; everything loads from `outputs/`.
- [ ] Notebooks run top-to-bottom in fresh Colab; seed 42.
- [ ] Your commits appear under your own GitHub account.

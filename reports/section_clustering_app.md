# Clustering & app (Faizan) — fill the [brackets] with YOUR results

## Q2 — patient profile clusters
Pipeline: StandardScaler → PCA ([n] components, [x]% variance) → K-Means. Diabetes label excluded from clustering.
k selection: elbow + silhouette (sampled) over k=2…10 → k=[ ] (silhouette [ ]); stability across 5 seeds (mean ARI) [ ].
PCA vs no PCA at the same k: silhouette [ ] vs [ ]; runtime [ ] vs [ ].
Clusters (edit names in `outputs/clusters/cluster_labels.csv`): table of size, diabetes rate, defining features.
Outliers: Isolation Forest flags [x]% of people; they differ by [ ]; diabetes rate among outliers [ ] vs [ ] overall.

## App
Architecture: Streamlit multipage; loads saved artifacts only (no training/downloading at start-up). Pages: overview, risk estimator, clusters, model performance, association rules, about.
Deployment: Streamlit Community Cloud from `main` (`docs/DEPLOY.md`). Public link: [url].
Safety: disclaimer on every page; scores are not calibrated probabilities; not medical advice.

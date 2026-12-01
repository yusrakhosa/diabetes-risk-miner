"""Fit PCA + K-Means, profile clusters, detect outliers, and save everything the app needs. Owner: Faizan.

    python -m scripts.train_clusters                # k chosen by silhouette in [3, 8]
    python -m scripts.train_clusters --k 5          # force k
    python -m scripts.train_clusters --fast         # 40k sample for a quick smoke run

Outputs in outputs/clusters/: scaler.joblib, pca.joblib, kmeans.joblib, cluster_profiles.csv,
cluster_labels.csv (EDIT the names by hand!), k_selection.csv, pca_vs_nopca.csv, outliers_summary.csv,
app_sample.csv.gz (what the app plots), summary.json.  Figures go to figures/clusters/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.clustering import (CLUSTER_DIR, FIG_DIR, SEED, choose_k, detect_outliers, fit_kmeans, fit_pca,
                            name_clusters, prepare, profile_clusters, stability, sweep_k)
from src.data import load_clean
from src.schema import FEATURES, TARGET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--var", type=float, default=0.85, help="PCA variance to keep")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--app-sample", type=int, default=25000)
    a = ap.parse_args()

    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    if a.fast:
        df = df.sample(min(40000, len(df)), random_state=SEED).reset_index(drop=True)
    print(f"{len(df):,} rows")

    Xs, scaler = prepare(df)
    pca, evr = fit_pca(Xs, a.var)
    Z = pca.transform(Xs)
    print(f"PCA: {pca.n_components_} components keep {evr[:pca.n_components_].sum():.1%} of variance")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(range(1, len(evr) + 1), np.cumsum(evr), marker="o")
    ax.axhline(a.var, ls="--", c="grey")
    ax.set_xlabel("components"); ax.set_ylabel("cumulative explained variance"); fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_variance.png", dpi=150); plt.close(fig)

    ks = range(2, 11)
    sw = sweep_k(Z, ks)
    sw.to_csv(CLUSTER_DIR / "k_selection.csv", index=False)
    k = a.k or choose_k(sw)
    print(sw.round(3).to_string(index=False), f"\nchosen k = {k}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(sw.k, sw.inertia, marker="o"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(sw.k, sw.silhouette, marker="o", c="C1"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
    ax[1].axvline(k, ls="--", c="grey"); fig.tight_layout()
    fig.savefig(FIG_DIR / "k_selection.png", dpi=150); plt.close(fig)

    # PCA vs no PCA (required comparison): same k range, silhouette on the same sample
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xs), size=min(15000, len(Xs)), replace=False)
    rows = []
    for name, M in (("with PCA", Z), ("without PCA", Xs)):
        t = time.time()
        km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(M)
        rows.append({"setting": name, "dims": M.shape[1], "k": k, "silhouette": silhouette_score(M[idx], km.labels_[idx]),
                     "seconds": round(time.time() - t, 1)})
    cmp_ = pd.DataFrame(rows); cmp_.to_csv(CLUSTER_DIR / "pca_vs_nopca.csv", index=False)
    print(cmp_.round(3).to_string(index=False))

    km = fit_kmeans(Z, k)
    labels = km.labels_
    ari = stability(Z, k)
    print(f"stability (mean ARI across 5 seeds) = {ari:.3f}")

    prof = profile_clusters(df, labels)
    prof.to_csv(CLUSTER_DIR / "cluster_profiles.csv", index=False)
    names = name_clusters(prof, df)
    names_path = CLUSTER_DIR / "cluster_labels.csv"
    if names_path.exists():
        print("cluster_labels.csv exists -> keeping your hand-edited names (delete it to regenerate).")
    else:
        names.to_csv(names_path, index=False)
    print(prof[["cluster", "size_pct", "diabetes_rate"]].to_string(index=False))

    out = detect_outliers(Z, labels, km.cluster_centers_)
    summ = out.groupby("cluster").agg(n=("iso_outlier", "size"), iso_outlier_pct=("iso_outlier", lambda s: 100 * s.mean()),
                                      far_pct=("far_from_center", lambda s: 100 * s.mean())).round(2).reset_index()
    summ["diabetes_rate_outliers"] = [df.loc[(labels == c) & out.iso_outlier.values, TARGET].mean() for c in summ.cluster]
    summ.to_csv(CLUSTER_DIR / "outliers_summary.csv", index=False)
    print(f"Isolation Forest outliers: {out.iso_outlier.mean():.2%}; diabetes rate among outliers "
          f"{df.loc[out.iso_outlier.values, TARGET].mean():.3f} vs overall {df[TARGET].mean():.3f}")

    # PCA scatter + profile heatmap
    samp = rng.choice(len(Z), size=min(8000, len(Z)), replace=False)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sc = ax.scatter(Z[samp, 0], Z[samp, 1], c=labels[samp], s=4, cmap="tab10", alpha=0.6)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(*sc.legend_elements(), title="cluster", loc="best")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pca_scatter.png", dpi=150); plt.close(fig)
    zprof = (prof.set_index("cluster")[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(zprof.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90); ax.set_yticks(range(len(zprof)), zprof.index)
    ax.set_ylabel("cluster"); fig.colorbar(im, label="z-score vs population"); fig.tight_layout()
    fig.savefig(FIG_DIR / "cluster_heatmap.png", dpi=150); plt.close(fig)

    # sample the app uses (no network / no training at app start-up)
    s = np.sort(rng.choice(len(df), size=min(a.app_sample, len(df)), replace=False))
    app = df.iloc[s].copy()
    app["cluster"] = labels[s]; app["pc1"] = Z[s, 0]; app["pc2"] = Z[s, 1]
    app["iso_outlier"] = out.iso_outlier.values[s]
    app.to_csv(CLUSTER_DIR / "app_sample.csv.gz", index=False)

    for n, o in (("scaler", scaler), ("pca", pca), ("kmeans", km)):
        joblib.dump(o, CLUSTER_DIR / f"{n}.joblib", compress=3)
    (CLUSTER_DIR / "summary.json").write_text(json.dumps({
        "n_rows": len(df), "pca_components": int(pca.n_components_), "pca_variance": float(evr[:pca.n_components_].sum()),
        "k": k, "silhouette_k": float(sw.loc[sw.k == k, "silhouette"].iloc[0]), "stability_ari": ari,
        "iso_outlier_pct": float(100 * out.iso_outlier.mean())}, indent=2))
    print("Saved to", CLUSTER_DIR)


if __name__ == "__main__":
    main()

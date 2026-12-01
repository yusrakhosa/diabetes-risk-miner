"""Q2 patient-profile clustering (PCA + K-Means) and outlier detection. Owner: Faizan.

Pipeline: StandardScaler -> PCA (keep enough components for ~85% variance) -> K-Means.
The diabetes label is NOT used for clustering; we compare clusters against it afterwards.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.schema import FEATURES, TARGET

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
CLUSTER_DIR = ROOT / "outputs" / "clusters"
FIG_DIR = ROOT / "figures" / "clusters"


def prepare(df: pd.DataFrame):
    """Return the standardised feature matrix (numpy) and the fitted scaler. Target column is excluded."""
    X = df[FEATURES]
    scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def fit_pca(Xs: np.ndarray, var_target: float = 0.85, seed: int = SEED):
    """PCA keeping the smallest number of components that explain `var_target` of the variance."""
    full = PCA(random_state=seed).fit(Xs)
    n = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), var_target) + 1)
    pca = PCA(n_components=n, random_state=seed).fit(Xs)
    return pca, full.explained_variance_ratio_


def sweep_k(Z: np.ndarray, ks=range(2, 11), sil_sample: int = 15000, seed: int = SEED) -> pd.DataFrame:
    """Elbow (inertia) + silhouette (on a random sample: silhouette is O(n^2)) + runtime for each k."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(sil_sample, len(Z)), replace=False)
    rows = []
    for k in ks:
        t = time.time()
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z[idx], km.labels_[idx]),
                     "seconds": round(time.time() - t, 1)})
    return pd.DataFrame(rows)


def choose_k(sweep: pd.DataFrame, k_min: int = 3, k_max: int = 8) -> int:
    """Highest silhouette inside [k_min, k_max] (k=2 is often trivially best, so it is excluded by default).
    Always sanity-check against the elbow plot and the interpretability of the clusters."""
    s = sweep[(sweep.k >= k_min) & (sweep.k <= k_max)]
    return int(s.loc[s.silhouette.idxmax(), "k"])


def fit_kmeans(Z: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)


def stability(Z: np.ndarray, k: int, seeds=(1, 2, 3, 4, 5)) -> float:
    """Mean pairwise adjusted Rand index between K-Means runs with different seeds (1.0 = identical)."""
    labs = [KMeans(n_clusters=k, n_init=3, random_state=s).fit_predict(Z) for s in seeds]
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
    return float(np.mean(aris))


def profile_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Per-cluster size, diabetes rate and feature means."""
    d = df.copy()
    d["cluster"] = labels
    g = d.groupby("cluster")
    prof = g[FEATURES].mean()
    prof.insert(0, "diabetes_rate", g[TARGET].mean())
    prof.insert(0, "size_pct", 100 * g.size() / len(d))
    prof.insert(0, "size", g.size())
    return prof.round(3).reset_index()


def name_clusters(profile: pd.DataFrame, df: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Auto-draft a cluster name from the features that deviate most from the population mean (in std units).
    Edit these names by hand in the notebook once you have looked at the profiles."""
    mu, sd = df[FEATURES].mean(), df[FEATURES].std().replace(0, 1)
    rows = []
    for _, r in profile.iterrows():
        z = ((r[FEATURES].astype(float) - mu) / sd).sort_values(key=np.abs, ascending=False).head(top)
        parts = [f"{'high' if v > 0 else 'low'} {f}" for f, v in z.items()]
        rows.append({"cluster": int(r["cluster"]), "auto_name": f"Cluster {int(r['cluster'])}: " + ", ".join(parts),
                     "description": f"{r['size_pct']:.1f}% of people; diabetes rate {100 * r['diabetes_rate']:.1f}%. "
                                    f"Distinguished by " + ", ".join(parts) + "."})
    return pd.DataFrame(rows)


def detect_outliers(Z: np.ndarray, labels: np.ndarray, centers: np.ndarray, contamination: float = 0.01,
                    seed: int = SEED) -> pd.DataFrame:
    """Two views of 'unusual' people: Isolation Forest score in PCA space, and distance to own cluster centre
    (flagged above the 99th percentile within the cluster)."""
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed, n_jobs=-1).fit(Z)
    out = pd.DataFrame({"cluster": labels, "iso_score": -iso.score_samples(Z), "iso_outlier": iso.predict(Z) == -1})
    out["dist_to_center"] = np.linalg.norm(Z - centers[labels], axis=1)
    thr = out.groupby("cluster")["dist_to_center"].transform(lambda s: s.quantile(0.99))
    out["far_from_center"] = out["dist_to_center"] > thr
    return out


def assign_cluster(row: pd.DataFrame, scaler, pca, kmeans) -> int:
    """Cluster id for one (or more) people. `row` must contain the 21 feature columns."""
    return kmeans.predict(pca.transform(scaler.transform(row[FEATURES])))

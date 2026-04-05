"""
analysis/clustering.py
----------------------
Customer segmentation via KMeans.
Includes elbow method, silhouette analysis, PCA projection.
Pure data functions — no Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import RANDOM_SEED, MAX_CLUSTERS, DEFAULT_N_CLUSTERS


# ---------------------------------------------------------------------------
# Feature set for clustering
# ---------------------------------------------------------------------------
CLUSTER_FEATURES = [
    "TotalSpend",
    "ItemsPurchased",
    "AverageRating",
    "DaysSinceLastPurchase",
    "SessionDuration",
    "EngagementScore",
]


@dataclass
class ClusteringResult:
    labels:          np.ndarray       # per-row cluster assignment
    n_clusters:      int
    inertia:         float
    silhouette:      float
    X_pca:           np.ndarray       # 2-D PCA projection
    pca_variance:    tuple[float, float]
    cluster_summary: pd.DataFrame     # mean of features per cluster
    df_with_labels:  pd.DataFrame     # original df + Cluster column


@dataclass
class ElbowData:
    ks:          list[int]
    inertias:    list[float]
    silhouettes: list[float]
    optimal_k:   int


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def elbow_analysis(df: pd.DataFrame, max_k: int = MAX_CLUSTERS) -> ElbowData:
    """
    Compute inertia and silhouette score for k = 2 … max_k.
    Used to build the elbow plot and recommend optimal k.
    """
    X, _ = _prepare(df)
    ks, inertias, sils = [], [], []
    for k in range(2, max_k + 1):
        km = _fit_kmeans(X, k)
        labels = km.labels_
        ks.append(k)
        inertias.append(float(km.inertia_))
        sils.append(float(silhouette_score(X, labels)))

    # Optimal k: largest silhouette (more robust than elbow heuristic)
    optimal_k = ks[int(np.argmax(sils))]
    return ElbowData(ks=ks, inertias=inertias, silhouettes=sils, optimal_k=optimal_k)


def fit_clusters(df: pd.DataFrame, n_clusters: int = DEFAULT_N_CLUSTERS) -> ClusteringResult:
    """
    Fit KMeans with n_clusters, reduce to 2D via PCA, compute silhouette.
    Returns a ClusteringResult.
    """
    X, available_features = _prepare(df)
    km = _fit_kmeans(X, n_clusters)
    labels = km.labels_

    # Silhouette score
    sil = float(silhouette_score(X, labels)) if n_clusters > 1 else 0.0

    # PCA projection (2 components)
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X)

    # Attach labels to df
    df_out = df.copy()
    df_out["Cluster"] = labels

    # Cluster summary
    summary = df_out.groupby("Cluster")[available_features].mean().round(2)
    summary["size"] = df_out.groupby("Cluster").size()
    summary["size_pct"] = (summary["size"] / len(df_out) * 100).round(1)

    return ClusteringResult(
        labels=labels,
        n_clusters=n_clusters,
        inertia=float(km.inertia_),
        silhouette=sil,
        X_pca=X_pca,
        pca_variance=(
            float(pca.explained_variance_ratio_[0]),
            float(pca.explained_variance_ratio_[1]),
        ),
        cluster_summary=summary,
        df_with_labels=df_out,
    )


def cluster_profiles(result: ClusteringResult) -> pd.DataFrame:
    """
    Return a human-readable profile for each cluster:
    e.g. "High Spender", "Occasional Buyer", etc.
    Labels are assigned by ranking TotalSpend per cluster.
    """
    summary = result.cluster_summary.copy()
    spend_ranks = summary["TotalSpend"].rank(ascending=False).astype(int)
    label_map = {1: "Premium", 2: "Regular", 3: "Occasional", 4: "At-Risk"}
    summary["Profile"] = spend_ranks.map(lambda r: label_map.get(r, f"Segment {r}"))
    return summary


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _prepare(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Scale clustering features; drop unavailable columns gracefully."""
    available = [c for c in CLUSTER_FEATURES if c in df.columns]
    X_raw = df[available].dropna().values.astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    return X_scaled, available


def _fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    return KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=RANDOM_SEED,
    ).fit(X)

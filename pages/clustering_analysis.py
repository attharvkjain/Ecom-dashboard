"""
pages/clustering_analysis.py
-----------------------------
K-Means customer segmentation: elbow method, silhouette score,
PCA scatter, cluster profiles and summary table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.clustering import (
    elbow_analysis,
    fit_clusters,
    cluster_profiles,
    CLUSTER_FEATURES,
)
from components.cards import cluster_summary_table
from components.charts import (
    elbow_plot,
    pca_cluster_scatter,
    box_plot,
    grouped_bar,
)
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, PLOTLY_LAYOUT, CLUSTER_COLORS, DEFAULT_N_CLUSTERS
from utils.helpers import silhouette_label
from utils.styling import insight_card


@st.cache_data(show_spinner="Running elbow analysis …")
def _cached_elbow(df_hash: str, _df: pd.DataFrame) -> object:
    return elbow_analysis(_df)


@st.cache_data(show_spinner="Fitting clusters …")
def _cached_clusters(df_hash: str, n: int, _df: pd.DataFrame) -> object:
    return fit_clusters(_df, n)


def render(df: pd.DataFrame) -> None:
    page_header(
        "Clustering Analysis",
        subtitle="K-Means customer segmentation with PCA visualisation and profile interpretation.",
        icon="🔵",
    )

    # ── Elbow + Silhouette ─────────────────────────────────────────────────
    tab_elbow, tab_segments, tab_profiles, tab_radar = st.tabs([
        "📐 Elbow Method",
        "🗺️ Segments",
        "📋 Profiles",
        "🕸️ Radar Chart",
    ])

    df_hash = str(len(df)) + str(df["TotalSpend"].mean())

    with tab_elbow:
        section_header("Finding Optimal K",
                       "Inertia drops sharply at the 'elbow'; silhouette peaks at the best K.")

        with st.spinner("Running elbow analysis …"):
            elbow_data = _cached_elbow(df_hash, df)

        col1, col2 = st.columns(2)
        with col1:
            fig_elbow = elbow_plot(elbow_data.ks, elbow_data.inertias)
            # Add optimal K marker
            opt_idx = elbow_data.ks.index(elbow_data.optimal_k)
            fig_elbow.add_trace(go.Scatter(
                x=[elbow_data.optimal_k],
                y=[elbow_data.inertias[opt_idx]],
                mode="markers",
                marker=dict(color=PALETTE["danger"], size=14, symbol="star"),
                name=f"Optimal K={elbow_data.optimal_k}",
            ))
            st.plotly_chart(fig_elbow, use_container_width=True)

        with col2:
            fig_sil = go.Figure(go.Scatter(
                x=elbow_data.ks,
                y=elbow_data.silhouettes,
                mode="lines+markers",
                line=dict(color=PALETTE["accent"], width=2),
                marker=dict(size=8),
                name="Silhouette",
            ))
            fig_sil.add_trace(go.Scatter(
                x=[elbow_data.optimal_k],
                y=[elbow_data.silhouettes[opt_idx]],
                mode="markers",
                marker=dict(color=PALETTE["danger"], size=14, symbol="star"),
                name=f"Best K={elbow_data.optimal_k}",
            ))
            fig_sil.update_layout(
                **PLOTLY_LAYOUT,
                title="Silhouette Score vs K",
                xaxis_title="K",
                yaxis_title="Silhouette Score",
            )
            st.plotly_chart(fig_sil, use_container_width=True)

        best_sil = max(elbow_data.silhouettes)
        insight_card(
            f"<b>Optimal K = {elbow_data.optimal_k}</b> (highest silhouette score: "
            f"{best_sil:.3f} — {silhouette_label(best_sil)}). "
            "The elbow in the inertia curve corroborates this choice. "
            "Silhouette scores measure cohesion (within-cluster) vs separation (between-cluster): "
            "values above 0.5 indicate well-separated clusters."
        )

    # ── Segments ─────────────────────────────────────────────────────────
    with tab_segments:
        n_k = st.slider(
            "Number of clusters", 2, 10,
            value=elbow_data.optimal_k if hasattr(elbow_data, "optimal_k") else DEFAULT_N_CLUSTERS,
            key="clust_k",
        )

        with st.spinner(f"Fitting {n_k} clusters …"):
            result = _cached_clusters(df_hash, n_k, df)

        c1, c2, c3 = st.columns(3)
        c1.metric("Clusters",        n_k)
        c2.metric("Silhouette Score", f"{result.silhouette:.4f}  ({silhouette_label(result.silhouette)})")
        c3.metric("Inertia",         f"{result.inertia:,.0f}")

        divider()

        col1, col2 = st.columns([3, 2])
        with col1:
            fig_pca = pca_cluster_scatter(
                result.X_pca,
                result.labels,
                title=f"Customer Segments in PCA Space (K={n_k})",
            )
            fig_pca.update_layout(
                xaxis_title=f"PC1 ({result.pca_variance[0]*100:.1f}% var)",
                yaxis_title=f"PC2 ({result.pca_variance[1]*100:.1f}% var)",
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        with col2:
            # Cluster size donut
            sizes = result.cluster_summary["size"].values
            labels = [f"Cluster {i}" for i in result.cluster_summary.index]
            from components.charts import pie_donut
            fig_size = pie_donut(labels, sizes.tolist(), title="Cluster Sizes")
            st.plotly_chart(fig_size, use_container_width=True)

        insight_card(
            f"PC1 + PC2 together explain "
            f"<b>{(result.pca_variance[0] + result.pca_variance[1]) * 100:.1f}%</b> of the "
            "variance in the feature space. Visually distinct clusters indicate the "
            "K-Means partitioning is meaningful in the original high-dimensional space."
        )

        # Spend distribution per cluster
        section_header("Spend Distribution per Cluster")
        fig_box_clust = box_plot(
            result.df_with_labels, "Cluster", "TotalSpend",
            title="Total Spend by Cluster",
        )
        st.plotly_chart(fig_box_clust, use_container_width=True)

    # ── Profiles ─────────────────────────────────────────────────────────
    with tab_profiles:
        section_header("Cluster Summary Statistics")
        n_k2 = st.slider("K", 2, 10,
                         value=elbow_data.optimal_k if hasattr(elbow_data, "optimal_k") else DEFAULT_N_CLUSTERS,
                         key="clust_k2")
        with st.spinner("Fitting …"):
            result2 = _cached_clusters(df_hash, n_k2, df)

        profiles = cluster_profiles(result2)

        # Summary table
        display_cols = [c for c in CLUSTER_FEATURES if c in profiles.columns] + ["size", "size_pct", "Profile"]
        display_cols = [c for c in display_cols if c in profiles.columns]
        st.dataframe(
            profiles[display_cols].style.background_gradient(
                subset=[c for c in ["TotalSpend", "ItemsPurchased"] if c in profiles.columns],
                cmap="Blues",
            ).format({c: "{:.2f}" for c in profiles.select_dtypes(float).columns}),
            use_container_width=True,
        )

        # Cluster mean comparison bar
        if "TotalSpend" in profiles.columns:
            fig_prof = go.Figure()
            for col in [c for c in CLUSTER_FEATURES if c in profiles.columns]:
                fig_prof.add_trace(go.Bar(
                    name=col,
                    x=[f"Cluster {i}" for i in profiles.index],
                    y=profiles[col],
                ))
            fig_prof.update_layout(
                **PLOTLY_LAYOUT,
                title="Mean Feature Values per Cluster",
                barmode="group",
            )
            st.plotly_chart(fig_prof, use_container_width=True)

    # ── Radar Chart ─────────────────────────────────────────────────────
    with tab_radar:
        section_header("Cluster Radar Chart",
                       "Normalised mean feature values per cluster.")
        n_k3 = st.slider("K for radar", 2, 6, value=min(4, elbow_data.optimal_k), key="clust_k3")
        with st.spinner("Fitting …"):
            result3 = _cached_clusters(df_hash, n_k3, df)

        profiles3 = cluster_profiles(result3)
        radar_cols = [c for c in CLUSTER_FEATURES if c in profiles3.columns]

        # Normalise to 0-1 per feature for radar
        norm = profiles3[radar_cols].copy()
        for col in radar_cols:
            rng = norm[col].max() - norm[col].min()
            norm[col] = (norm[col] - norm[col].min()) / rng if rng > 0 else 0.5

        fig_radar = go.Figure()
        for i, (idx, row) in enumerate(norm.iterrows()):
            vals = row.tolist()
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=radar_cols + [radar_cols[0]],
                fill="toself",
                name=f"Cluster {idx}",
                line=dict(color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)]),
                fillcolor=CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
                opacity=0.25,
            ))
        fig_radar.update_layout(
            **PLOTLY_LAYOUT,
            title="Cluster Feature Profiles (Normalised)",
            polar=dict(
                radialaxis=dict(visible=True, color="#94A3B8", gridcolor="#334155"),
                angularaxis=dict(color="#94A3B8", gridcolor="#334155"),
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        insight_card(
            "The radar chart reveals the behavioural fingerprint of each segment. "
            "A cluster that dominates on <b>TotalSpend</b> and <b>ItemsPurchased</b> "
            "but is low on <b>DaysSinceLastPurchase</b> represents your most valuable "
            "active customers — prime targets for loyalty rewards."
        )

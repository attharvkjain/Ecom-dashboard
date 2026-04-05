"""
pages/overview.py
-----------------
Dataset Overview page: KPIs, missing values, correlation heatmap,
feature distributions and a statistical summary table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from analysis.statistics import (
    feature_statistics,
    missing_value_report,
    normality_tests,
    correlation_pairs,
)
from components.cards import kpi_row
from components.charts import (
    correlation_heatmap,
    histogram_kde,
    pie_donut,
    grouped_bar,
)
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, CATEGORY_COLORS, PLOTLY_LAYOUT
from utils.styling import insight_card, section_label


def render(df: pd.DataFrame) -> None:
    """Entry point called by app.py for the Overview page."""
    page_header(
        "Dataset Overview",
        subtitle="High-level summary of the e-commerce customer behaviour dataset.",
        icon="📊",
    )

    # ── KPI strip ──────────────────────────────────────────────────────────
    kpi_row(df)
    divider()

    # ── Tabs ───────────────────────────────────────────────────────────────
    tab_summary, tab_missing, tab_corr, tab_distributions, tab_stats = st.tabs([
        "📋 Summary",
        "🔍 Missing Values",
        "🔗 Correlations",
        "📈 Distributions",
        "📐 Statistics Table",
    ])

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – Summary
    # ─────────────────────────────────────────────────────────────────────
    with tab_summary:
        section_header("Dataset at a Glance")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows",          f"{len(df):,}")
        c2.metric("Columns",       df.shape[1])
        c3.metric("Memory Usage",  f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

        st.markdown("##### Feature Types")
        type_counts = df.dtypes.astype(str).value_counts().reset_index()
        type_counts.columns = ["dtype", "count"]
        fig_types = pie_donut(
            type_counts["dtype"].tolist(),
            type_counts["count"].tolist(),
            title="Column Data Types",
        )
        fig_types.update_layout(height=300)
        st.plotly_chart(fig_types, use_container_width=True)

        with st.expander("📄 Raw Schema"):
            schema = pd.DataFrame({
                "Column":   df.columns.tolist(),
                "Dtype":    df.dtypes.astype(str).tolist(),
                "Non-Null": df.notna().sum().tolist(),
                "Unique":   [df[c].nunique() for c in df.columns],
                "Sample":   [str(df[c].iloc[0]) for c in df.columns],
            })
            st.dataframe(schema, use_container_width=True)

        # Membership & gender overview
        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            mem_counts = df["MembershipType"].value_counts()
            fig_mem = pie_donut(
                mem_counts.index.tolist(),
                mem_counts.values.tolist(),
                title="Membership Distribution",
            )
            st.plotly_chart(fig_mem, use_container_width=True)
        with col_b:
            gen_counts = df["Gender"].value_counts()
            fig_gen = pie_donut(
                gen_counts.index.tolist(),
                gen_counts.values.tolist(),
                title="Gender Distribution",
            )
            st.plotly_chart(fig_gen, use_container_width=True)

        insight_card(
            "<b>Dataset composition:</b> The dataset contains "
            f"<b>{len(df):,} customer records</b> with "
            f"<b>{df['MembershipType'].nunique()} membership tiers</b> and "
            f"<b>{df['Gender'].nunique()} gender categories</b>. "
            "Customer lifetime spend and session behaviour are the primary "
            "targets for downstream modelling."
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – Missing Values
    # ─────────────────────────────────────────────────────────────────────
    with tab_missing:
        section_header("Missing Value Analysis",
                       "Columns with zero missing values indicate a clean dataset.")
        report = missing_value_report(df)

        col1, col2 = st.columns([3, 2])
        with col1:
            fig_miss = go.Figure(go.Bar(
                x=report.index.tolist(),
                y=report["missing_pct"].tolist(),
                marker_color=[
                    PALETTE["danger"] if v > 5 else
                    PALETTE["warning"] if v > 0 else
                    PALETTE["accent"]
                    for v in report["missing_pct"]
                ],
            ))
            fig_miss.update_layout(
                **PLOTLY_LAYOUT,
                title="Missing Value % per Column",
                xaxis_title="Column",
                yaxis_title="Missing %",
                height=350,
            )
            st.plotly_chart(fig_miss, use_container_width=True)
        with col2:
            st.dataframe(
                report[["missing_count", "missing_pct", "dtype"]].style.format(
                    {"missing_pct": "{:.2f}%"}
                ),
                use_container_width=True,
                height=350,
            )

        total_missing = report["missing_count"].sum()
        if total_missing == 0:
            insight_card(
                "✅ <b>No missing values detected.</b> The dataset is complete — "
                "no imputation strategy is required for any analysis module."
            )
        else:
            insight_card(
                f"⚠️ <b>{total_missing:,} missing values</b> detected across "
                f"{(report['missing_count'] > 0).sum()} columns. "
                "Numeric columns were median-imputed; categorical columns were "
                "mode-imputed during the loading phase."
            )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Correlations
    # ─────────────────────────────────────────────────────────────────────
    with tab_corr:
        section_header("Correlation Heatmap",
                       "Lower triangle shown; colour encodes Pearson r.")
        fig_corr = correlation_heatmap(df, title="Feature Correlation Matrix")
        st.plotly_chart(fig_corr, use_container_width=True)

        pairs = correlation_pairs(df, threshold=0.25)
        if not pairs.empty:
            st.markdown("##### Strongest Feature Pairs (|r| ≥ 0.25)")
            st.dataframe(pairs.head(10), use_container_width=True)
            top = pairs.iloc[0]
            insight_card(
                f"<b>Highest correlation:</b> <code>{top['feature_1']}</code> ↔ "
                f"<code>{top['feature_2']}</code> with r = <b>{top['r']:.3f}</b> "
                f"(R² = {top['r_sq']:.3f}), suggesting "
                f"{'a strong' if abs(top['r']) > 0.6 else 'a moderate'} linear relationship."
            )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 – Distributions
    # ─────────────────────────────────────────────────────────────────────
    with tab_distributions:
        section_header("Feature Distribution Overview")
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        sel_feat = st.selectbox("Select feature", numeric_cols, key="ov_dist_feat")
        n_bins = st.slider("Histogram bins", 10, 80, 30, key="ov_dist_bins")

        fig_hist = histogram_kde(df[sel_feat], title=f"Distribution of {sel_feat}",
                                 nbins=n_bins)
        plot_and_insight(
            fig_hist,
            f"<b>{sel_feat}</b> — mean: {df[sel_feat].mean():.2f}, "
            f"median: {df[sel_feat].median():.2f}, "
            f"skewness: {df[sel_feat].skew():.3f}. "
            + (
                "The distribution is right-skewed, indicating a concentration "
                "of lower values with a long tail of high spenders."
                if df[sel_feat].skew() > 0.5 else
                "Left-skewed: most values cluster near the upper end."
                if df[sel_feat].skew() < -0.5 else
                "The distribution is approximately symmetric."
            ),
            key="ov_hist",
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 5 – Statistics Table
    # ─────────────────────────────────────────────────────────────────────
    with tab_stats:
        section_header("Statistical Properties Table",
                       "Computed for all numeric features.")
        stats_df = feature_statistics(df)

        st.dataframe(
            stats_df.style.background_gradient(
                subset=["skewness", "kurtosis"],
                cmap="RdYlGn_r",
            ).format({
                col: "{:.4f}" for col in stats_df.select_dtypes(float).columns
            }),
            use_container_width=True,
            height=420,
        )

        with st.expander("🧪 Normality Tests"):
            norm = normality_tests(df)
            st.dataframe(norm, use_container_width=True)
            non_normal = norm[~norm["is_normal"]]
            if not non_normal.empty:
                insight_card(
                    f"<b>{len(non_normal)} feature(s)</b> reject normality at α = 0.05 "
                    f"({', '.join(non_normal.index.tolist()[:4])}). "
                    "Non-parametric tests (Mann-Whitney U) are used as alternatives "
                    "in the Statistical Inference page."
                )

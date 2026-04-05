"""
pages/statistical_inference.py
--------------------------------
Hypothesis testing: t-tests, ANOVA, Mann-Whitney U, chi-squared,
confidence interval visualisation and sampling distribution demo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

from analysis.inference import (
    welch_ttest,
    one_way_anova,
    mann_whitney,
    chi_squared_test,
    group_confidence_intervals,
)
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, PLOTLY_LAYOUT, CATEGORY_COLORS
from utils.helpers import interpret_p_value
from utils.styling import insight_card


def render(df: pd.DataFrame) -> None:
    page_header(
        "Statistical Inference",
        subtitle="Hypothesis tests, confidence intervals and effect size estimation.",
        icon="🔬",
    )

    tab_ttest, tab_anova, tab_chi2, tab_ci, tab_clt = st.tabs([
        "📊 T-Test",
        "🔷 ANOVA",
        "🔲 Chi-Squared",
        "📏 Confidence Intervals",
        "🎲 CLT Demo",
    ])

    numeric_opts = [c for c in ["TotalSpend", "SessionDuration", "AverageRating",
                                 "ItemsPurchased", "DaysSinceLastPurchase", "EngagementScore"]
                    if c in df.columns]
    cat_opts = [c for c in ["Gender", "MembershipType", "DeviceType",
                              "SatisfactionLevel", "PreferredCategory"]
                if c in df.columns]

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – T-Test
    # ─────────────────────────────────────────────────────────────────────
    with tab_ttest:
        section_header("Welch's Independent Samples T-Test",
                       "H₀: The means of the two groups are equal.")

        col1, col2, col3 = st.columns(3)
        feat_t = col1.selectbox("Numeric feature", numeric_opts, key="tt_feat")
        grp_col_t = col2.selectbox("Group by", cat_opts, key="tt_grp")
        groups_available = sorted(df[grp_col_t].dropna().unique().tolist())

        if len(groups_available) < 2:
            st.warning("Select a column with at least 2 groups.")
        else:
            g1 = col3.selectbox("Group A", groups_available, index=0, key="tt_ga")
            g2 = col3.selectbox("Group B", groups_available, index=min(1, len(groups_available)-1), key="tt_gb")
            alpha = st.slider("Significance level α", 0.01, 0.10, 0.05, 0.005, key="tt_alpha")

            if g1 == g2:
                st.warning("Please select two different groups.")
            else:
                result = welch_ttest(df, feat_t, grp_col_t, g1, g2, alpha)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("t-statistic",  f"{result.t_stat:.4f}")
                c2.metric("p-value",      f"{result.p_value:.4f}")
                c3.metric("Cohen's d",    f"{result.cohens_d:.3f}  ({result.effect})")
                c4.metric("Reject H₀?",  "✅ Yes" if result.reject_h0 else "❌ No")

                c5, c6 = st.columns(2)
                c5.metric(f"Mean ({g1})", f"{result.mean_a:.4f}")
                c6.metric(f"Mean ({g2})", f"{result.mean_b:.4f}")

                st.info(f"**Result:** {interpret_p_value(result.p_value, alpha)}")

                # Visualise the two distributions
                fig_t = go.Figure()
                for label, color in [(g1, PALETTE["primary"]), (g2, PALETTE["accent"])]:
                    s = df.loc[df[grp_col_t] == label, feat_t].dropna()
                    x = np.linspace(s.min(), s.max(), 200)
                    kde = stats.gaussian_kde(s)
                    fig_t.add_trace(go.Scatter(
                        x=x, y=kde(x),
                        mode="lines", name=label,
                        fill="tozeroy", opacity=0.45,
                        line=dict(color=color, width=2),
                    ))
                fig_t.update_layout(
                    **PLOTLY_LAYOUT,
                    title=f"KDE: {feat_t} — {g1} vs {g2}",
                    xaxis_title=feat_t, yaxis_title="Density",
                )
                plot_and_insight(
                    fig_t,
                    f"Welch's t({result.df:.0f}) = {result.t_stat:.3f}, p = {result.p_value:.4f}. "
                    f"95% CI on difference: [{result.ci_diff[0]:.3f}, {result.ci_diff[1]:.3f}]. "
                    f"Effect size: Cohen's d = {result.cohens_d:.3f} ({result.effect}). "
                    + (
                        f"The difference is <b>statistically significant</b> at α = {alpha}."
                        if result.reject_h0 else
                        f"No significant difference detected at α = {alpha}."
                    ),
                    key="tt_kde",
                )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – ANOVA
    # ─────────────────────────────────────────────────────────────────────
    with tab_anova:
        section_header("One-Way ANOVA",
                       "H₀: All group means are equal (≥ 3 groups). Effect size: η².")
        feat_a = st.selectbox("Numeric feature", numeric_opts, key="anova_feat")
        grp_a  = st.selectbox("Group by", cat_opts, key="anova_grp")
        alpha_a = st.slider("α", 0.01, 0.10, 0.05, 0.005, key="anova_alpha")

        result_a = one_way_anova(df, feat_a, grp_a, alpha_a)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F-statistic", f"{result_a.f_stat:.4f}")
        c2.metric("p-value",     f"{result_a.p_value:.4f}")
        c3.metric("η² (eta²)",  f"{result_a.eta_sq:.4f}")
        c4.metric("Reject H₀?", "✅ Yes" if result_a.reject_h0 else "❌ No")

        st.info(f"**Result:** {interpret_p_value(result_a.p_value, alpha_a)}")

        # Group means with error bars
        ci_df = group_confidence_intervals(df, feat_a, grp_a)
        fig_ci_a = go.Figure()
        for i, row in ci_df.iterrows():
            fig_ci_a.add_trace(go.Bar(
                x=[row["group"]], y=[row["mean"]],
                error_y=dict(type="data", array=[row["error"]], visible=True,
                             color=PALETTE["text_muted"]),
                marker_color=CATEGORY_COLORS[i % len(CATEGORY_COLORS)],
                name=row["group"],
            ))
        fig_ci_a.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Mean {feat_a} by {grp_a} (95% CI error bars)",
            showlegend=False,
        )
        plot_and_insight(
            fig_ci_a,
            f"F({len(result_a.groups)-1}, …) = {result_a.f_stat:.3f}, "
            f"p = {result_a.p_value:.4f}. "
            f"η² = {result_a.eta_sq:.3f} — " +
            (
                "large effect size (≥ 0.14)." if result_a.eta_sq >= 0.14 else
                "medium effect size (0.06–0.14)." if result_a.eta_sq >= 0.06 else
                "small effect size (< 0.06)."
            ),
            key="anova_bar",
        )

        with st.expander("Group Statistics"):
            groups_df = pd.DataFrame(result_a.groups).T
            st.dataframe(groups_df, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Chi-Squared
    # ─────────────────────────────────────────────────────────────────────
    with tab_chi2:
        section_header("Chi-Squared Test of Independence",
                       "H₀: The two categorical variables are independent.")
        col1, col2 = st.columns(2)
        var_a = col1.selectbox("Variable A", cat_opts, index=0, key="chi_a")
        var_b = col2.selectbox("Variable B", cat_opts, index=min(1, len(cat_opts)-1), key="chi_b")

        if var_a == var_b:
            st.warning("Select two different variables.")
        else:
            result_c = chi_squared_test(df, var_a, var_b)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("χ²",          f"{result_c.chi2:.4f}")
            c2.metric("p-value",      f"{result_c.p_value:.4f}")
            c3.metric("dof",          result_c.dof)
            c4.metric("Cramér's V",   f"{result_c.cramers_v:.4f}")

            st.info(f"**Result:** {interpret_p_value(result_c.p_value)}")

            # Heatmap of the contingency table
            ct = pd.crosstab(df[var_a], df[var_b], normalize="index") * 100
            fig_ct = go.Figure(go.Heatmap(
                z=ct.values,
                x=ct.columns.tolist(),
                y=ct.index.tolist(),
                colorscale=[[0, PALETTE["bg_card"]], [1, PALETTE["primary"]]],
                text=ct.round(1).values,
                texttemplate="%{text}%",
                showscale=True,
            ))
            fig_ct.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Contingency Table: {var_a} × {var_b} (row-normalised %)",
            )
            plot_and_insight(
                fig_ct,
                f"Cramér's V = {result_c.cramers_v:.3f} — " +
                (
                    "strong association." if result_c.cramers_v > 0.3 else
                    "moderate association." if result_c.cramers_v > 0.1 else
                    "weak association."
                ) +
                f" χ²({result_c.dof}) = {result_c.chi2:.2f}, p = {result_c.p_value:.4f}.",
                key="chi2_hm",
            )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 – Confidence Intervals
    # ─────────────────────────────────────────────────────────────────────
    with tab_ci:
        section_header("Confidence Interval Comparison",
                       "95% CI for the group mean. Non-overlapping intervals ≈ significant difference.")
        feat_ci  = st.selectbox("Feature", numeric_opts, key="ci_feat")
        grp_ci   = st.selectbox("Group by", cat_opts, key="ci_grp")
        level_ci = st.slider("Confidence level", 0.80, 0.99, 0.95, 0.01, key="ci_level")

        ci_df2 = group_confidence_intervals(df, feat_ci, grp_ci, level_ci)
        fig_ci2 = go.Figure()
        for i, row in ci_df2.iterrows():
            fig_ci2.add_trace(go.Scatter(
                x=[row["group"], row["group"], row["group"]],
                y=[row["ci_lower"], row["mean"], row["ci_upper"]],
                mode="lines+markers",
                marker=dict(size=[8, 14, 8], color=CATEGORY_COLORS[i % len(CATEGORY_COLORS)]),
                line=dict(color=CATEGORY_COLORS[i % len(CATEGORY_COLORS)], width=3),
                name=row["group"],
            ))
        fig_ci2.update_layout(
            **PLOTLY_LAYOUT,
            title=f"{int(level_ci*100)}% Confidence Intervals — {feat_ci} by {grp_ci}",
            yaxis_title=feat_ci,
        )
        plot_and_insight(
            fig_ci2,
            "Each vertical line spans the confidence interval for the group mean. "
            "The large dot marks the sample mean. "
            "Groups whose CIs do not overlap are likely to be statistically distinct.",
            key="ci_plot",
        )
        st.dataframe(ci_df2.round(4), use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 5 – CLT Demo
    # ─────────────────────────────────────────────────────────────────────
    with tab_clt:
        section_header("Central Limit Theorem Demo",
                       "Demonstrates how the sampling distribution of the mean approaches normality.")
        feat_clt  = st.selectbox("Population feature", numeric_opts, key="clt_feat")
        sample_n   = st.slider("Sample size (n)", 5, 500, 30, key="clt_n")
        n_draws    = st.slider("Number of repeated draws", 100, 5000, 1000, key="clt_draws")

        population = df[feat_clt].dropna().values
        rng = np.random.default_rng(42)
        sample_means = [
            rng.choice(population, size=sample_n, replace=True).mean()
            for _ in range(n_draws)
        ]

        fig_clt = go.Figure()
        fig_clt.add_trace(go.Histogram(
            x=sample_means, nbinsx=50,
            histnorm="probability density",
            marker_color=PALETTE["primary"], opacity=0.7,
            name="Sample Means",
        ))
        # Overlay theoretical normal
        mu_hat = np.mean(sample_means)
        se_hat = np.std(sample_means)
        xs = np.linspace(mu_hat - 4*se_hat, mu_hat + 4*se_hat, 300)
        fig_clt.add_trace(go.Scatter(
            x=xs, y=stats.norm.pdf(xs, mu_hat, se_hat),
            mode="lines",
            line=dict(color=PALETTE["warning"], width=2.5),
            name="Normal(μ̂, SE²)",
        ))
        fig_clt.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Sampling Distribution of X̄  (n={sample_n}, {n_draws} draws)",
            xaxis_title=f"Sample Mean of {feat_clt}",
            yaxis_title="Density",
        )
        st.plotly_chart(fig_clt, use_container_width=True)

        pop_std = np.std(population)
        theoretical_se = pop_std / np.sqrt(sample_n)
        insight_card(
            f"Population σ = {pop_std:.3f} → Theoretical SE = σ/√n = {theoretical_se:.3f}. "
            f"Empirical SE from {n_draws} draws: {se_hat:.3f}. "
            "As n increases, the sampling distribution converges to Normal regardless of the "
            "population distribution — the Central Limit Theorem in action."
        )

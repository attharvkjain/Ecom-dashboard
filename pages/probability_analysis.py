"""
pages/probability_analysis.py
------------------------------
Probability distribution fitting, KDE, probability calculations
and statistical properties of numeric features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

from analysis.distributions import (
    fit_best_distribution,
    probability_above,
    probability_between,
    percentile_lookup,
    distribution_moments,
)
from components.cards import stats_cards, ci_card
from components.charts import histogram_kde
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, PLOTLY_LAYOUT
from utils.helpers import summary_stats
from utils.styling import insight_card, section_label


def render(df: pd.DataFrame) -> None:
    page_header(
        "Probability Distribution Analysis",
        subtitle="Fit parametric distributions, compute probabilities and explore statistical moments.",
        icon="🎲",
    )

    numeric_cols = [
        c for c in ["TotalSpend", "SessionDuration", "ItemsPurchased",
                    "AverageRating", "DaysSinceLastPurchase", "EngagementScore"]
        if c in df.columns
    ]

    tab_fit, tab_moments, tab_prob, tab_qq = st.tabs([
        "📊 Distribution Fit",
        "📐 Statistical Moments",
        "🎯 Probability Calculator",
        "📉 Q-Q Plot",
    ])

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – Distribution Fit
    # ─────────────────────────────────────────────────────────────────────
    with tab_fit:
        section_header("Best-Fit Distribution")
        st.markdown(
            "_Distributions are ranked by AIC (Akaike Information Criterion) — "
            "lower AIC = better fit, penalised for complexity._"
        )

        sel_feat = st.selectbox("Feature", numeric_cols, key="dist_feat")
        n_bins   = st.slider("Histogram bins", 10, 80, 35, key="dist_bins")
        n_show   = st.slider("Show top N distributions", 1, 5, 3, key="dist_n")

        data = df[sel_feat].dropna()

        with st.spinner("Fitting distributions …"):
            fits = fit_best_distribution(data)

        if not fits:
            st.warning("No distribution could be fit to this feature (possibly non-positive data).")
        else:
            # Histogram
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=data,
                nbinsx=n_bins,
                name="Data",
                marker_color=PALETTE["neutral"],
                opacity=0.5,
                histnorm="probability density",
            ))

            # KDE
            kde = stats.gaussian_kde(data)
            kde_x = np.linspace(data.min(), data.max(), 300)
            fig.add_trace(go.Scatter(
                x=kde_x, y=kde(kde_x),
                mode="lines", name="KDE",
                line=dict(color=PALETTE["warning"], width=2.5),
            ))

            colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["secondary"],
                      PALETTE["danger"], PALETTE["warning"]]
            for i, fit in enumerate(fits[:n_show]):
                fig.add_trace(go.Scatter(
                    x=fit.fitted_pdf_x,
                    y=fit.fitted_pdf_y,
                    mode="lines",
                    name=f"{fit.distribution} (AIC={fit.aic:.0f})",
                    line=dict(color=colors[i], width=2, dash="dash"),
                ))

            fig.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Distribution Fitting — {sel_feat}",
                xaxis_title=sel_feat,
                yaxis_title="Probability Density",
            )
            plot_and_insight(
                fig,
                f"<b>Best fit:</b> <code>{fits[0].distribution}</code> "
                f"(AIC = {fits[0].aic:.1f}, K-S p-value = {fits[0].ks_pvalue:.4f}). "
                + (
                    f"The K-S test does not reject the fit at α = 0.05 — "
                    f"the {fits[0].distribution} distribution is a plausible model."
                    if fits[0].ks_pvalue > 0.05 else
                    f"The K-S test rejects the {fits[0].distribution} fit (p = {fits[0].ks_pvalue:.4f}); "
                    "the empirical KDE may better represent the true distribution."
                ),
                key="dist_fit_hist",
            )

            # Fit ranking table
            fit_df = pd.DataFrame([
                {
                    "Distribution": f.distribution,
                    "AIC":          round(f.aic, 2),
                    "KS Stat":      round(f.ks_stat, 4),
                    "KS p-value":   round(f.ks_pvalue, 4),
                    "Plausible":    "✅" if f.ks_pvalue > 0.05 else "❌",
                }
                for f in fits
            ])
            st.dataframe(fit_df, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – Statistical Moments
    # ─────────────────────────────────────────────────────────────────────
    with tab_moments:
        section_header("Statistical Properties of Distributions")
        sel_feat2 = st.selectbox("Feature", numeric_cols, key="mom_feat")
        data2 = df[sel_feat2].dropna()

        moments = distribution_moments(data2)
        s = summary_stats(data2)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean (μ)",        f"{moments['mean']:.4f}")
        c2.metric("Variance (σ²)",   f"{moments['variance']:.4f}")
        c3.metric("Skewness",        f"{moments['skewness']:.4f}")
        c4.metric("Excess Kurtosis", f"{moments['kurtosis']:.4f}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Std Dev (σ)",    f"{s['std']:.4f}")
        c6.metric("Median",         f"{s['median']:.4f}")
        c7.metric("IQR",            f"{s['q75'] - s['q25']:.4f}")
        c8.metric("Outlier %",
                  f"{((data2 < s['q25'] - 1.5*(s['q75']-s['q25'])) | (data2 > s['q75'] + 1.5*(s['q75']-s['q25']))).mean()*100:.1f}%")

        divider()
        ci_card(data2, sel_feat2)

        divider()
        # Empirical CDF
        section_header("Empirical Cumulative Distribution Function (ECDF)")
        x_sorted = np.sort(data2)
        y_ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
        fig_ecdf = go.Figure(go.Scatter(
            x=x_sorted, y=y_ecdf,
            mode="lines",
            line=dict(color=PALETTE["primary"], width=2),
            name="ECDF",
        ))
        # Highlight median
        med = float(data2.median())
        fig_ecdf.add_vline(x=med, line_dash="dash", line_color=PALETTE["warning"],
                           annotation_text=f"Median={med:.1f}")
        fig_ecdf.update_layout(
            **PLOTLY_LAYOUT,
            title=f"ECDF — {sel_feat2}",
            xaxis_title=sel_feat2,
            yaxis_title="Cumulative Probability",
        )
        st.plotly_chart(fig_ecdf, use_container_width=True)

        skew_interp = (
            "right-skewed (positive): long tail of high values, most data concentrated at the low end"
            if moments["skewness"] > 0.5 else
            "left-skewed (negative): concentrated at high values with a low-end tail"
            if moments["skewness"] < -0.5 else
            "approximately symmetric"
        )
        kurt_interp = (
            "leptokurtic (heavy tails, sharp peak)" if moments["kurtosis"] > 1 else
            "platykurtic (light tails, flat peak)" if moments["kurtosis"] < -1 else
            "mesokurtic (near-normal tails)"
        )
        insight_card(
            f"<b>{sel_feat2}</b> is {skew_interp} and {kurt_interp}. "
            f"95% confidence interval for the mean: "
            f"[{s['ci_lower']:.3f}, {s['ci_upper']:.3f}]."
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Probability Calculator
    # ─────────────────────────────────────────────────────────────────────
    with tab_prob:
        section_header("Empirical Probability Calculator",
                       "Probabilities are computed from the sample empirical distribution.")
        sel_feat3 = st.selectbox("Feature", numeric_cols, key="prob_feat")
        data3 = df[sel_feat3].dropna()

        calc_type = st.radio(
            "Calculation type",
            ["P(X > threshold)", "P(lower < X < upper)", "Percentile rank of a value"],
            horizontal=True,
        )

        if calc_type == "P(X > threshold)":
            threshold = st.slider(
                "Threshold",
                float(data3.min()), float(data3.max()),
                float(data3.mean()),
                key="prob_thresh",
            )
            p = probability_above(data3, threshold)
            st.metric(f"P({sel_feat3} > {threshold:.2f})", f"{p:.4f}  ({p*100:.1f}%)")
            insight_card(
                f"<b>{p*100:.1f}%</b> of customers have {sel_feat3} above "
                f"<b>{threshold:.2f}</b>. This corresponds to approximately "
                f"{int(p * len(df)):,} customers in the current filtered dataset."
            )

        elif calc_type == "P(lower < X < upper)":
            col_lo, col_hi = st.columns(2)
            lo = col_lo.number_input("Lower bound", value=float(data3.quantile(0.25)),
                                     key="prob_lo")
            hi = col_hi.number_input("Upper bound", value=float(data3.quantile(0.75)),
                                     key="prob_hi")
            if lo >= hi:
                st.error("Lower bound must be less than upper bound.")
            else:
                p = probability_between(data3, lo, hi)
                st.metric(f"P({lo:.2f} < {sel_feat3} < {hi:.2f})",
                           f"{p:.4f}  ({p*100:.1f}%)")
                insight_card(
                    f"<b>{p*100:.1f}%</b> of customers fall in the range "
                    f"[{lo:.2f}, {hi:.2f}] for {sel_feat3}."
                )

        else:
            value = st.number_input(
                "Value to look up",
                value=float(data3.mean()),
                key="prob_val",
            )
            prank = percentile_lookup(data3, value)
            st.metric(f"Percentile rank of {value:.2f}", f"{prank:.1f}th percentile")
            insight_card(
                f"A value of <b>{value:.2f}</b> for {sel_feat3} ranks higher than "
                f"<b>{prank:.1f}%</b> of customers in the filtered dataset."
            )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 – Q-Q Plot
    # ─────────────────────────────────────────────────────────────────────
    with tab_qq:
        section_header("Q-Q Plot",
                       "Tests how closely the empirical distribution matches a theoretical one.")
        sel_feat4 = st.selectbox("Feature", numeric_cols, key="qq_feat")
        ref_dist   = st.selectbox(
            "Reference distribution",
            ["Normal", "Exponential", "Uniform"],
            key="qq_dist",
        )
        data4 = df[sel_feat4].dropna().values

        if ref_dist == "Normal":
            (osm, osr), (slope, intercept, r) = stats.probplot(data4, dist="norm")
        elif ref_dist == "Exponential":
            (osm, osr), (slope, intercept, r) = stats.probplot(data4, dist="expon")
        else:
            (osm, osr), (slope, intercept, r) = stats.probplot(data4, dist="uniform")

        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(
            x=list(osm), y=list(osr),
            mode="markers",
            marker=dict(color=PALETTE["primary"], size=4, opacity=0.6),
            name="Data quantiles",
        ))
        x_line = np.array([min(osm), max(osm)])
        fig_qq.add_trace(go.Scatter(
            x=x_line, y=slope * x_line + intercept,
            mode="lines",
            line=dict(color=PALETTE["warning"], width=2, dash="dash"),
            name=f"{ref_dist} reference",
        ))
        fig_qq.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Q-Q Plot: {sel_feat4} vs {ref_dist}",
            xaxis_title=f"Theoretical {ref_dist} Quantiles",
            yaxis_title="Sample Quantiles",
        )
        st.plotly_chart(fig_qq, use_container_width=True)
        insight_card(
            f"Points closely following the diagonal indicate that <b>{sel_feat4}</b> "
            f"is well-described by a {ref_dist} distribution. "
            "Systematic S-curves indicate skewness; heavy deviations at the ends "
            "indicate heavier-than-expected tails."
        )

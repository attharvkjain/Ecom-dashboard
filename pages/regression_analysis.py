"""
pages/regression_analysis.py
-----------------------------
Linear regression analysis: simple OLS, multiple regression,
residual diagnostics, and coefficient interpretation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analysis.regression import (
    simple_ols,
    multiple_ols,
    coefficient_importance,
)
from components.charts import (
    scatter_with_regression,
    residual_plot,
)
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, PLOTLY_LAYOUT, CATEGORY_COLORS
from utils.helpers import interpret_p_value
from utils.styling import insight_card, section_label


# ---------------------------------------------------------------------------
# Predefined regression pairs (contextually meaningful)
# ---------------------------------------------------------------------------
SIMPLE_PAIRS = [
    ("SessionDuration", "TotalSpend"),
    ("ItemsPurchased",  "TotalSpend"),
    ("EngagementScore", "TotalSpend"),
    ("AverageRating",   "TotalSpend"),
    ("DaysSinceLastPurchase", "TotalSpend"),
    ("SessionDuration", "ItemsPurchased"),
]

MULTI_FEATURES = [
    "SessionDuration",
    "ItemsPurchased",
    "AverageRating",
    "DaysSinceLastPurchase",
    "EngagementScore",
]


def render(df: pd.DataFrame) -> None:
    page_header(
        "Regression Analysis",
        subtitle="OLS linear regression: fit, diagnostics and coefficient interpretation.",
        icon="📈",
    )

    tab_simple, tab_multiple, tab_diagnostics = st.tabs([
        "📏 Simple OLS",
        "📊 Multiple Regression",
        "🔬 Diagnostics",
    ])

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – Simple OLS
    # ─────────────────────────────────────────────────────────────────────
    with tab_simple:
        section_header("Simple Linear Regression")
        st.markdown(
            "_Fits_ `target = β₀ + β₁·feature + ε` _using Ordinary Least Squares._"
        )

        pair_labels = [f"{x} → {y}" for x, y in SIMPLE_PAIRS]
        sel_pair = st.selectbox("Select feature → target pair", pair_labels,
                                key="reg_pair")
        feat, tgt = SIMPLE_PAIRS[pair_labels.index(sel_pair)]

        result = simple_ols(df, feat, tgt)

        # KPI row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²",          f"{result.r_squared:.4f}")
        c2.metric("Adj. R²",     f"{result.adj_r2:.4f}")
        c3.metric("RMSE",        f"{result.rmse:.2f}")
        c4.metric("n",           f"{result.n:,}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Slope (β₁)",  f"{result.slope:.4f}")
        c6.metric("Intercept",   f"{result.intercept:.4f}")
        c7.metric("p (slope)",   f"{result.p_slope:.4f}")
        c8.metric("F-stat",      f"{result.f_stat:.2f}")

        divider()

        # Scatter + regression line
        fig_scatter = scatter_with_regression(
            df, feat, tgt,
            title=f"{feat} vs {tgt} — OLS Regression",
        )
        plot_and_insight(
            fig_scatter,
            f"<b>Model:</b> {tgt} = {result.intercept:.3f} + {result.slope:.3f} × {feat}<br>"
            f"A one-unit increase in <b>{feat}</b> is associated with a "
            f"<b>{result.slope:+.3f}</b> change in <b>{tgt}</b>. "
            f"The slope 95% CI is [{result.ci_slope[0]:.3f}, {result.ci_slope[1]:.3f}]. "
            f"The model explains <b>{result.r_squared * 100:.1f}%</b> of variance — "
            + (
                "a strong fit." if result.r_squared > 0.5 else
                "moderate explanatory power." if result.r_squared > 0.2 else
                "limited explanatory power; non-linear effects or confounders may be present."
            ),
            key="reg_scatter",
        )

        # p-value interpretation
        st.info(f"**Slope significance:** {interpret_p_value(result.p_slope)}")

        # Confidence interval band
        with st.expander("📋 Full OLS Summary"):
            st.text(result.summary_text)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – Multiple Regression
    # ─────────────────────────────────────────────────────────────────────
    with tab_multiple:
        section_header("Multiple Linear Regression",
                       "Features are standardised (Z-score) before fitting for coefficient comparability.")

        available = [f for f in MULTI_FEATURES if f in df.columns]
        sel_feats = st.multiselect(
            "Select features (≥ 2)",
            available,
            default=available[:4],
            key="reg_multi_feats",
        )
        sel_target = st.selectbox("Target variable",
                                  ["TotalSpend", "ItemsPurchased", "AverageRating"],
                                  key="reg_multi_tgt")

        if len(sel_feats) < 2:
            st.warning("Please select at least 2 features.")
        else:
            result_m = multiple_ols(df, sel_feats, sel_target)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("R²",            f"{result_m.r_squared:.4f}")
            c2.metric("Adj. R²",       f"{result_m.adj_r2:.4f}")
            c3.metric("RMSE",          f"{result_m.rmse:.2f}")
            c4.metric("CV R² (mean)",  f"{result_m.cv_r2_mean:.4f} ± {result_m.cv_r2_std:.4f}")

            divider()

            col1, col2 = st.columns(2)
            with col1:
                # Coefficient importance
                imp = coefficient_importance(result_m)
                fig_coef = go.Figure(go.Bar(
                    y=imp["feature"],
                    x=imp["importance"],
                    orientation="h",
                    marker=dict(
                        color=imp["importance"],
                        colorscale=[[0, PALETTE["bg_card"]], [1, PALETTE["primary"]]],
                        showscale=False,
                    ),
                    text=imp["importance"].round(4),
                    textposition="outside",
                ))
                fig_coef.update_layout(
                    **PLOTLY_LAYOUT,
                    title="|Standardised Coefficient| Importance",
                    xaxis_title="|β|",
                    height=350,
                )
                st.plotly_chart(fig_coef, use_container_width=True)

            with col2:
                # Predicted vs Actual
                fig_pa = go.Figure()
                fig_pa.add_trace(go.Scatter(
                    x=result_m.y_true, y=result_m.y_pred,
                    mode="markers",
                    marker=dict(color=PALETTE["primary"], size=4, opacity=0.5),
                    name="Predicted vs Actual",
                ))
                lo = min(result_m.y_true.min(), result_m.y_pred.min())
                hi = max(result_m.y_true.max(), result_m.y_pred.max())
                fig_pa.add_trace(go.Scatter(
                    x=[lo, hi], y=[lo, hi],
                    mode="lines",
                    line=dict(color=PALETTE["warning"], dash="dash"),
                    name="Perfect Fit",
                ))
                fig_pa.update_layout(
                    **PLOTLY_LAYOUT,
                    title="Predicted vs Actual",
                    xaxis_title="Actual", yaxis_title="Predicted",
                    height=350,
                )
                st.plotly_chart(fig_pa, use_container_width=True)

            top_feat = imp.iloc[0]["feature"]
            insight_card(
                f"<b>{top_feat}</b> is the strongest predictor of {sel_target} "
                f"(|β| = {imp.iloc[0]['importance']:.4f}) after standardisation. "
                f"The model achieves R² = <b>{result_m.r_squared:.3f}</b> with "
                f"CV R² = {result_m.cv_r2_mean:.3f} ± {result_m.cv_r2_std:.3f}, "
                "indicating " +
                ("good generalisation." if result_m.cv_r2_mean > 0.4 else
                 "the model may benefit from additional features or non-linear terms.")
            )

            with st.expander("📋 Full OLS Summary"):
                st.text(result_m.summary_text)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Diagnostics
    # ─────────────────────────────────────────────────────────────────────
    with tab_diagnostics:
        section_header("Residual Diagnostics",
                       "Good residuals are centred at zero with no systematic pattern.")

        pair_labels2 = [f"{x} → {y}" for x, y in SIMPLE_PAIRS]
        sel_pair2 = st.selectbox("Select pair for diagnostics", pair_labels2,
                                 key="reg_diag_pair")
        feat2, tgt2 = SIMPLE_PAIRS[pair_labels2.index(sel_pair2)]
        result2 = simple_ols(df, feat2, tgt2)

        fig_resid = residual_plot(result2.y_true, result2.y_pred,
                                  title=f"Residual Diagnostics — {feat2} → {tgt2}")
        plot_and_insight(
            fig_resid,
            "The left panel shows residuals vs fitted values — "
            "a random cloud around zero indicates homoscedasticity. "
            "The right panel overlays a normal curve on the residual distribution; "
            "heavy tails suggest outliers or model mis-specification.",
            key="reg_resid",
        )

        # Q-Q plot
        import scipy.stats as stats_module
        res = result2.residuals
        (osm, osr), (slope, intercept, r) = stats_module.probplot(res)
        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(
            x=list(osm), y=list(osr),
            mode="markers",
            marker=dict(color=PALETTE["primary"], size=4, opacity=0.6),
            name="Residuals",
        ))
        x_line = np.array([min(osm), max(osm)])
        fig_qq.add_trace(go.Scatter(
            x=x_line, y=slope * x_line + intercept,
            mode="lines",
            line=dict(color=PALETTE["warning"], width=2),
            name="Normal Reference",
        ))
        fig_qq.update_layout(
            **PLOTLY_LAYOUT,
            title="Q-Q Plot of Residuals",
            xaxis_title="Theoretical Quantiles",
            yaxis_title="Sample Quantiles",
        )
        st.plotly_chart(fig_qq, use_container_width=True)

        insight_card(
            "Points hugging the diagonal reference line indicate normally distributed "
            "residuals — a key OLS assumption. Systematic deviations at the tails "
            "suggest heteroscedasticity or influential outliers that may warrant "
            "robust regression or feature transformation."
        )

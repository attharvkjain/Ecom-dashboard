"""
pages/time_series_analysis.py
------------------------------
Monthly revenue trends, moving averages, rolling statistics,
seasonality analysis and stationarity testing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analysis.timeseries import (
    build_time_series,
    revenue_by_weekday,
    revenue_by_quarter,
)
from components.charts import time_series_line, grouped_bar
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, PLOTLY_LAYOUT, CATEGORY_COLORS
from utils.styling import insight_card


@st.cache_data(show_spinner="Building time series …")
def _cached_ts(df_hash: str, _df: pd.DataFrame) -> object:
    return build_time_series(_df)


def render(df: pd.DataFrame) -> None:
    page_header(
        "Time Series Analysis",
        subtitle="Monthly revenue trends, rolling statistics, seasonality and stationarity testing.",
        icon="🕐",
    )

    if "PurchaseDate" not in df.columns:
        st.warning("No `PurchaseDate` column found — time series analysis unavailable.")
        return

    df_hash = str(len(df)) + str(df["TotalSpend"].mean())
    ts_result = _cached_ts(df_hash, df)
    monthly = ts_result.monthly

    if monthly.empty:
        st.warning("Not enough data to build a time series (need ≥ 3 months).")
        return

    tab_trend, tab_rolling, tab_seasonal, tab_weekday, tab_stats = st.tabs([
        "📈 Trend",
        "📉 Rolling Stats",
        "📆 Seasonality",
        "📅 Day of Week",
        "🔬 Stationarity",
    ])

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – Trend
    # ─────────────────────────────────────────────────────────────────────
    with tab_trend:
        section_header("Monthly Revenue Trend")

        # KPI row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Months",   len(monthly))
        c2.metric("Peak Revenue",   f"${monthly['Revenue'].max():,.0f}")
        c3.metric("Trend Slope",    f"${ts_result.trend_slope:+,.2f}/month")
        c4.metric("Total Growth",   f"{ts_result.trend_pct:+.1f}%")

        divider()

        # Revenue + moving averages
        ma_cols = [c for c in monthly.columns if c.startswith("Revenue_ma")]
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=monthly["Date"], y=monthly["Revenue"],
            name="Monthly Revenue",
            marker_color=PALETTE["primary"],
            opacity=0.6,
        ))
        colors = [PALETTE["warning"], PALETTE["accent"], PALETTE["secondary"]]
        for i, col in enumerate(ma_cols):
            label = col.replace("Revenue_ma", "") + "-Month MA"
            fig_trend.add_trace(go.Scatter(
                x=monthly["Date"], y=monthly[col],
                mode="lines", name=label,
                line=dict(color=colors[i % len(colors)], width=2.5),
            ))
        fig_trend.update_layout(
            **PLOTLY_LAYOUT,
            title="Monthly Revenue with Moving Averages",
            xaxis_title="Month",
            yaxis_title="Revenue ($)",
            barmode="overlay",
        )
        plot_and_insight(
            fig_trend,
            f"Monthly revenue shows a <b>{'positive' if ts_result.trend_slope > 0 else 'negative'}</b> "
            f"trend of <b>${ts_result.trend_slope:+,.2f}/month</b> "
            f"({ts_result.trend_pct:+.1f}% total change over the observed period). "
            "Moving averages smooth out month-to-month volatility to reveal the underlying trend.",
            key="ts_trend",
        )

        # Orders
        fig_orders = go.Figure(go.Scatter(
            x=monthly["Date"], y=monthly["Orders"],
            mode="lines+markers",
            line=dict(color=PALETTE["accent"], width=2),
            marker=dict(size=6),
            name="Monthly Orders",
        ))
        fig_orders.update_layout(
            **PLOTLY_LAYOUT,
            title="Monthly Order Volume",
            xaxis_title="Month",
            yaxis_title="Orders",
        )
        st.plotly_chart(fig_orders, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – Rolling Stats
    # ─────────────────────────────────────────────────────────────────────
    with tab_rolling:
        section_header("Rolling Mean and Standard Deviation")

        window = st.slider("Rolling window (months)", 2, min(12, len(monthly)//2 or 2), 3,
                           key="ts_window")

        roll_mean = monthly["Revenue"].rolling(window, min_periods=1).mean()
        roll_std  = monthly["Revenue"].rolling(window, min_periods=1).std().fillna(0)

        fig_roll = go.Figure()
        fig_roll.add_trace(go.Scatter(
            x=monthly["Date"], y=monthly["Revenue"],
            mode="lines", name="Revenue",
            line=dict(color=PALETTE["neutral"], width=1.5),
        ))
        fig_roll.add_trace(go.Scatter(
            x=monthly["Date"], y=roll_mean,
            mode="lines", name=f"{window}-Month Rolling Mean",
            line=dict(color=PALETTE["primary"], width=2.5),
        ))
        # Shaded ± 1 std band
        fig_roll.add_trace(go.Scatter(
            x=list(monthly["Date"]) + list(monthly["Date"])[::-1],
            y=list(roll_mean + roll_std) + list((roll_mean - roll_std))[::-1],
            fill="toself",
            fillcolor="rgba(37,99,235,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="± 1 Std Dev",
        ))
        fig_roll.update_layout(
            **PLOTLY_LAYOUT,
            title=f"{window}-Month Rolling Mean ± Std Dev",
            xaxis_title="Month",
            yaxis_title="Revenue ($)",
        )
        plot_and_insight(
            fig_roll,
            f"The shaded band represents ±1 rolling standard deviation. "
            "Periods where the band widens indicate higher revenue volatility — "
            "potentially driven by seasonal promotions or external shocks.",
            key="ts_rolling",
        )

        # Rolling AOV
        roll_aov = monthly["AvgOrderValue"].rolling(window, min_periods=1).mean()
        fig_aov = go.Figure()
        fig_aov.add_trace(go.Scatter(
            x=monthly["Date"], y=monthly["AvgOrderValue"],
            mode="lines", name="Avg Order Value",
            line=dict(color=PALETTE["neutral"], width=1),
            opacity=0.6,
        ))
        fig_aov.add_trace(go.Scatter(
            x=monthly["Date"], y=roll_aov,
            mode="lines", name=f"{window}-Month MA",
            line=dict(color=PALETTE["accent"], width=2.5),
        ))
        fig_aov.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Average Order Value — {window}-Month Rolling Mean",
            xaxis_title="Month",
            yaxis_title="AOV ($)",
        )
        st.plotly_chart(fig_aov, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Seasonality
    # ─────────────────────────────────────────────────────────────────────
    with tab_seasonal:
        section_header("Quarterly Revenue Pattern")
        qtly = revenue_by_quarter(df)

        if qtly.empty:
            st.info("Quarterly data not available.")
        else:
            fig_q = go.Figure()
            fig_q.add_trace(go.Bar(
                x=qtly["Quarter"], y=qtly["Revenue"],
                marker_color=CATEGORY_COLORS[:len(qtly)],
                text=qtly["Revenue"].apply(lambda v: f"${v:,.0f}"),
                textposition="outside",
                name="Revenue",
            ))
            fig_q.update_layout(
                **PLOTLY_LAYOUT,
                title="Revenue by Quarter",
                xaxis_title="Quarter",
                yaxis_title="Revenue ($)",
                showlegend=False,
            )
            plot_and_insight(
                fig_q,
                f"<b>{qtly.loc[qtly['Revenue'].idxmax(), 'Quarter']}</b> is the strongest quarter "
                f"(${qtly['Revenue'].max():,.0f}) suggesting seasonal demand peaks. "
                "Quarters with lower performance are targets for promotional campaigns.",
                key="ts_qtly",
            )

        # Month-over-month change
        if len(monthly) >= 2:
            section_header("Month-over-Month Revenue Change (%)")
            monthly_mom = monthly.copy()
            monthly_mom["MoM_pct"] = monthly_mom["Revenue"].pct_change() * 100

            fig_mom = go.Figure(go.Bar(
                x=monthly_mom["Date"].iloc[1:],
                y=monthly_mom["MoM_pct"].iloc[1:],
                marker_color=[
                    PALETTE["accent"] if v >= 0 else PALETTE["danger"]
                    for v in monthly_mom["MoM_pct"].iloc[1:]
                ],
                text=monthly_mom["MoM_pct"].iloc[1:].round(1).apply(lambda v: f"{v:+.1f}%"),
                textposition="outside",
            ))
            fig_mom.add_hline(y=0, line_color=PALETTE["text_muted"], line_dash="dash")
            fig_mom.update_layout(
                **PLOTLY_LAYOUT,
                title="Month-over-Month Revenue Growth (%)",
                xaxis_title="Month",
                yaxis_title="MoM Change (%)",
                showlegend=False,
            )
            st.plotly_chart(fig_mom, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 – Day of Week
    # ─────────────────────────────────────────────────────────────────────
    with tab_weekday:
        section_header("Revenue by Day of Week")
        dow = revenue_by_weekday(df)

        if dow.empty:
            st.info("Day-of-week data not available.")
        else:
            fig_dow = go.Figure(go.Bar(
                x=dow["DayOfWeek"],
                y=dow["AvgSpend"],
                marker_color=CATEGORY_COLORS[:7],
                text=dow["AvgSpend"].round(2).apply(lambda v: f"${v:,.2f}"),
                textposition="outside",
            ))
            fig_dow.update_layout(
                **PLOTLY_LAYOUT,
                title="Average Order Value by Day of Week",
                xaxis_title="Day",
                yaxis_title="Avg Spend ($)",
                showlegend=False,
            )
            plot_and_insight(
                fig_dow,
                f"<b>{dow.loc[dow['AvgSpend'].idxmax(), 'DayOfWeek']}</b> has the highest average "
                f"order value (${dow['AvgSpend'].max():,.2f}). "
                "Day-of-week patterns can inform email send times and flash-sale scheduling.",
                key="ts_dow",
            )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 5 – Stationarity
    # ─────────────────────────────────────────────────────────────────────
    with tab_stats:
        section_header("Stationarity — Augmented Dickey-Fuller Test",
                       "H₀: The time series has a unit root (non-stationary).")

        c1, c2, c3 = st.columns(3)
        c1.metric("ADF p-value",   f"{ts_result.adf_pvalue:.4f}")
        c2.metric("Stationary?",   "✅ Yes" if ts_result.is_stationary else "❌ No")
        c3.metric("Trend Slope",   f"${ts_result.trend_slope:+,.2f}/month")

        if ts_result.is_stationary:
            st.success("The revenue series is stationary at α = 0.05 (ADF rejects H₀). "
                       "ARIMA models can be fitted without differencing.")
        else:
            st.warning(
                f"The revenue series is **non-stationary** (ADF p = {ts_result.adf_pvalue:.4f}). "
                "First-difference the series before fitting ARIMA-family models."
            )

        # Differenced series
        section_header("First-Differenced Revenue (Removes Trend)")
        monthly_diff = monthly.copy()
        monthly_diff["Revenue_diff"] = monthly_diff["Revenue"].diff()

        fig_diff = go.Figure(go.Scatter(
            x=monthly_diff["Date"].iloc[1:],
            y=monthly_diff["Revenue_diff"].iloc[1:],
            mode="lines",
            line=dict(color=PALETTE["secondary"], width=2),
            name="ΔRevenue",
        ))
        fig_diff.add_hline(y=0, line_color=PALETTE["text_muted"], line_dash="dash")
        fig_diff.update_layout(
            **PLOTLY_LAYOUT,
            title="First-Differenced Monthly Revenue",
            xaxis_title="Month",
            yaxis_title="ΔRevenue ($)",
        )
        plot_and_insight(
            fig_diff,
            "First differencing removes linear trend and often induces stationarity. "
            "A series fluctuating randomly around zero after differencing satisfies "
            "the stationarity assumption required for ARIMA forecasting.",
            key="ts_diff",
        )

        if ts_result.decomp is not None:
            section_header("Seasonal Decomposition (Additive)")
            decomp = ts_result.decomp
            fig_decomp = make_subplots(rows=4, cols=1,
                                       subplot_titles=["Observed", "Trend", "Seasonal", "Residual"],
                                       shared_xaxes=True)
            series_map = {
                1: ("Observed", decomp.observed),
                2: ("Trend",    decomp.trend),
                3: ("Seasonal", decomp.seasonal),
                4: ("Residual", decomp.resid),
            }
            colors_d = [PALETTE["primary"], PALETTE["accent"],
                        PALETTE["warning"], PALETTE["secondary"]]
            for row, (name, series) in series_map.items():
                fig_decomp.add_trace(go.Scatter(
                    x=series.index, y=series.values,
                    mode="lines", name=name,
                    line=dict(color=colors_d[row-1], width=1.5),
                ), row=row, col=1)
            fig_decomp.update_layout(**PLOTLY_LAYOUT, title="Seasonal Decomposition", height=700)
            fig_decomp.update_xaxes(**PLOTLY_LAYOUT["xaxis"])
            fig_decomp.update_yaxes(**PLOTLY_LAYOUT["yaxis"])
            st.plotly_chart(fig_decomp, use_container_width=True)

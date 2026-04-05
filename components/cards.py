"""
components/cards.py
-------------------
Reusable Streamlit metric card helpers.
These wrap st.metric and custom HTML cards for a consistent look.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from utils.helpers import fmt_currency, fmt_number, fmt_pct, summary_stats


def kpi_row(df: pd.DataFrame) -> None:
    """
    Render the top-level KPI row: 5 metric cards in a single st.columns row.
    Used on the overview and customer behaviour pages.
    """
    total_customers  = len(df)
    total_revenue    = df["TotalSpend"].sum()
    avg_order_value  = df["TotalSpend"].mean()
    avg_rating       = df["AverageRating"].mean()
    discount_rate    = df["DiscountApplied"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers",  fmt_number(total_customers))
    c2.metric("Total Revenue",    fmt_currency(total_revenue))
    c3.metric("Avg Order Value",  fmt_currency(avg_order_value))
    c4.metric("Avg Rating",       f"{avg_rating:.2f} / 5")
    c5.metric("Discount Rate",    fmt_pct(discount_rate))


def stats_cards(series: pd.Series, label: str) -> None:
    """
    Display a 4-column row of statistical property cards for *series*.
    Shows mean, std-dev, skewness and kurtosis.
    """
    s = summary_stats(series)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Mean {label}",     fmt_number(s["mean"]))
    c2.metric("Std Dev",           fmt_number(s["std"]))
    c3.metric("Skewness",          f"{s['skewness']:.3f}")
    c4.metric("Excess Kurtosis",   f"{s['kurtosis']:.3f}")


def ci_card(series: pd.Series, label: str, level: float = 0.95) -> None:
    """Display a two-column card with the confidence interval bounds."""
    from utils.helpers import confidence_interval
    lo, hi = confidence_interval(series, level)
    c1, c2 = st.columns(2)
    c1.metric(f"{int(level*100)}% CI Lower ({label})", fmt_number(lo))
    c2.metric(f"{int(level*100)}% CI Upper ({label})", fmt_number(hi))


def cluster_summary_table(df: pd.DataFrame, cluster_col: str = "Cluster") -> None:
    """
    Render a styled DataFrame summarising numeric stats per cluster.
    """
    numeric = df.select_dtypes(include="number").columns.tolist()
    numeric = [c for c in numeric if c != cluster_col]
    summary = (
        df.groupby(cluster_col)[numeric]
        .agg(["mean", "median", "count"])
        .round(2)
    )
    # Flatten multi-level columns
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index()
    st.dataframe(summary, use_container_width=True)

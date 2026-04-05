"""
analysis/timeseries.py
-----------------------
Monthly purchase trend analysis, rolling statistics and simple trend
decomposition using statsmodels.
Pure data functions — no Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from utils.preprocessing import aggregate_monthly, add_rolling


@dataclass
class TimeSeriesResult:
    monthly:     pd.DataFrame   # Date, Revenue, Orders, AvgOrderValue + MA cols
    trend_slope: float          # linear regression slope on Revenue
    trend_pct:   float          # % change from first to last period
    is_stationary: bool         # ADF test result
    adf_pvalue:  float
    decomp:      object | None  # statsmodels DecomposeResult or None


def build_time_series(
    df: pd.DataFrame,
    value_col: str = "TotalSpend",
    ma_windows: list[int] | None = None,
) -> TimeSeriesResult:
    """
    Aggregate to monthly granularity and compute rolling statistics.

    Parameters
    ----------
    ma_windows : list of int
        Window sizes (months) for moving averages.
        Defaults to [3, 6].
    """
    if ma_windows is None:
        ma_windows = [3, 6]

    monthly = aggregate_monthly(df, value_col)

    if monthly.empty or len(monthly) < 3:
        return TimeSeriesResult(
            monthly=monthly, trend_slope=0.0, trend_pct=0.0,
            is_stationary=False, adf_pvalue=1.0, decomp=None,
        )

    monthly = monthly.sort_values("Date").reset_index(drop=True)
    monthly = add_rolling(monthly, "Revenue", ma_windows)

    # ── Linear trend on revenue ─────────────────────────────────────────
    x = np.arange(len(monthly))
    slope, *_ = np.polyfit(x, monthly["Revenue"], 1)
    first, last = monthly["Revenue"].iloc[0], monthly["Revenue"].iloc[-1]
    trend_pct = (last - first) / first * 100 if first != 0 else 0.0

    # ── Stationarity (ADF test) ─────────────────────────────────────────
    adf_result = adfuller(monthly["Revenue"].dropna(), autolag="AIC")
    adf_pvalue = float(adf_result[1])

    # ── Seasonal decomposition (requires ≥ 2 full periods) ─────────────
    decomp = None
    if len(monthly) >= 24:
        try:
            decomp = seasonal_decompose(
                monthly.set_index("Date")["Revenue"],
                model="additive",
                period=12,
                extrapolate_trend="freq",
            )
        except Exception:  # noqa: BLE001
            pass

    return TimeSeriesResult(
        monthly=monthly,
        trend_slope=float(slope),
        trend_pct=float(trend_pct),
        is_stationary=adf_pvalue < 0.05,
        adf_pvalue=adf_pvalue,
        decomp=decomp,
    )


def revenue_by_weekday(df: pd.DataFrame) -> pd.DataFrame:
    """Average revenue per day-of-week (for bar chart)."""
    if "DayOfWeek" not in df.columns:
        return pd.DataFrame()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    agg = df.groupby("DayOfWeek")["TotalSpend"].agg(["mean", "sum", "count"])
    agg = agg.reindex(order).reset_index()
    agg.columns = ["DayOfWeek", "AvgSpend", "TotalRevenue", "Orders"]
    return agg


def revenue_by_quarter(df: pd.DataFrame) -> pd.DataFrame:
    """Total revenue per quarter."""
    if "PurchaseQuarter" not in df.columns:
        return pd.DataFrame()
    agg = (
        df.groupby("PurchaseQuarter")["TotalSpend"]
        .agg(["sum", "count", "mean"])
        .reset_index()
    )
    agg.columns = ["Quarter", "Revenue", "Orders", "AvgOrderValue"]
    return agg.sort_values("Quarter")

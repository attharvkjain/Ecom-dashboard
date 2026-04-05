"""
analysis/statistics.py
----------------------
Descriptive and distributional statistics for numeric features.
Returns plain Python / pandas objects — no Streamlit calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats as stats

from utils.helpers import summary_stats, confidence_interval


def feature_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a comprehensive stats table for all numeric features.

    Columns: mean, median, std, variance, skewness, kurtosis,
             min, max, q25, q75, ci_lower, ci_upper, outlier_pct
    """
    numeric = df.select_dtypes(include=np.number)
    rows = []
    for col in numeric.columns:
        s = summary_stats(df[col])
        # IQR-based outlier percentage
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        outlier_mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        s["outlier_pct"] = outlier_mask.mean() * 100
        s["feature"] = col
        rows.append(s)
    table = pd.DataFrame(rows).set_index("feature")
    return table.round(4)


def normality_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run Shapiro-Wilk (n ≤ 5 000) or D'Agostino-Pearson (n > 5 000)
    normality tests on each numeric column.

    Returns a DataFrame with columns: statistic, p_value, is_normal.
    """
    numeric = df.select_dtypes(include=np.number)
    rows = []
    for col in numeric.columns:
        data = df[col].dropna()
        n = len(data)
        if n < 3:
            continue
        if n <= 5_000:
            stat, p = stats.shapiro(data)
            test = "Shapiro-Wilk"
        else:
            stat, p = stats.normaltest(data)
            test = "D'Agostino-Pearson"
        rows.append({
            "feature":    col,
            "test":       test,
            "statistic":  round(float(stat), 4),
            "p_value":    round(float(p), 6),
            "is_normal":  p > 0.05,
        })
    return pd.DataFrame(rows).set_index("feature")


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing value counts and percentages per column."""
    missing = df.isna().sum()
    pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
    report["dtype"] = df.dtypes.astype(str)
    return report[report["missing_count"] >= 0].sort_values("missing_count", ascending=False)


def correlation_pairs(df: pd.DataFrame, threshold: float = 0.3) -> pd.DataFrame:
    """
    Return strongly correlated numeric feature pairs (|r| ≥ threshold).
    Useful for displaying top correlations in prose.
    """
    corr = df.select_dtypes(include=np.number).corr()
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if abs(r) >= threshold:
                pairs.append({
                    "feature_1": cols[i],
                    "feature_2": cols[j],
                    "r":         round(r, 4),
                    "r_sq":      round(r ** 2, 4),
                })
    return pd.DataFrame(pairs).sort_values("r", key=abs, ascending=False)

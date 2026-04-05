"""
utils/helpers.py
----------------
Miscellaneous formatting, statistical, and display helpers shared across pages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats as stats
from config import CONFIDENCE_LEVEL


# ---------------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------------

def fmt_currency(value: float, prefix: str = "$") -> str:
    """Format a number as a currency string, e.g. $1,234.56."""
    return f"{prefix}{value:,.2f}"


def fmt_pct(value: float, decimals: int = 1) -> str:
    """Format a fraction (0–1) as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def fmt_number(value: float | int, decimals: int = 2) -> str:
    """Format a number with thousands separators."""
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{value:,.{decimals}f}"


# ---------------------------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------------------------

def confidence_interval(
    series: pd.Series,
    level: float = CONFIDENCE_LEVEL,
) -> tuple[float, float]:
    """
    Compute a confidence interval for the mean using the t-distribution.

    Returns
    -------
    (lower, upper) as floats.
    """
    data = series.dropna()
    n = len(data)
    if n < 2:
        return float(data.mean()), float(data.mean())
    se = stats.sem(data)
    t_crit = stats.t.ppf((1 + level) / 2, df=n - 1)
    margin = t_crit * se
    mean = data.mean()
    return float(mean - margin), float(mean + margin)


def summary_stats(series: pd.Series) -> dict[str, float]:
    """Return a rich dictionary of descriptive statistics."""
    data = series.dropna()
    lo, hi = confidence_interval(data)
    return {
        "count":      int(len(data)),
        "mean":       float(data.mean()),
        "median":     float(data.median()),
        "std":        float(data.std()),
        "variance":   float(data.var()),
        "skewness":   float(data.skew()),
        "kurtosis":   float(data.kurtosis()),
        "min":        float(data.min()),
        "max":        float(data.max()),
        "q25":        float(data.quantile(0.25)),
        "q75":        float(data.quantile(0.75)),
        "ci_lower":   lo,
        "ci_upper":   hi,
    }


def cohens_d(group1: pd.Series, group2: pd.Series) -> float:
    """
    Compute Cohen's d effect size between two independent samples.
    Uses pooled standard deviation.
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((group1.mean() - group2.mean()) / pooled_std)


def interpret_cohens_d(d: float) -> str:
    """Verbal interpretation of Cohen's d."""
    ad = abs(d)
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


def interpret_p_value(p: float, alpha: float = 0.05) -> str:
    """One-line plain-English verdict for a p-value."""
    if p < 0.001:
        return "highly significant (p < 0.001) — strong evidence against H₀"
    if p < alpha:
        return f"significant (p = {p:.4f}) — reject H₀ at α = {alpha}"
    return f"not significant (p = {p:.4f}) — fail to reject H₀ at α = {alpha}"


# ---------------------------------------------------------------------------
# Silhouette scoring label
# ---------------------------------------------------------------------------

def silhouette_label(score: float) -> str:
    if score > 0.7:
        return "Excellent"
    if score > 0.5:
        return "Good"
    if score > 0.25:
        return "Fair"
    return "Poor"

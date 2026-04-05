"""
analysis/distributions.py
--------------------------
Fit parametric probability distributions to numeric features.
Computes goodness-of-fit statistics and probability calculations.
Pure data functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as stats


CANDIDATE_DISTRIBUTIONS = [
    ("Normal",      stats.norm),
    ("Log-Normal",  stats.lognorm),
    ("Exponential", stats.expon),
    ("Gamma",       stats.gamma),
    ("Weibull",     stats.weibull_min),
    ("Beta",        stats.beta),
]


@dataclass
class FitResult:
    distribution: str
    params:       tuple
    aic:          float          # Akaike Information Criterion
    ks_stat:      float          # Kolmogorov-Smirnov statistic
    ks_pvalue:    float
    fitted_pdf_x: np.ndarray
    fitted_pdf_y: np.ndarray


def fit_best_distribution(series: pd.Series) -> list[FitResult]:
    """
    Fit multiple distributions to *series* and return them ordered by AIC
    (lower = better).

    Only distributions that produce valid fits are returned.
    """
    data = series.dropna().values.astype(float)
    # Lognormal requires all-positive data
    results = []
    for name, dist in CANDIDATE_DISTRIBUTIONS:
        if name in ("Log-Normal", "Exponential", "Gamma", "Weibull", "Beta"):
            if np.any(data <= 0):
                continue
        try:
            params = dist.fit(data)
            # Log-likelihood
            loglik = np.sum(dist.logpdf(data, *params))
            k = len(params)            # number of parameters
            aic = 2 * k - 2 * loglik

            # K-S test
            ks_stat, ks_pvalue = stats.kstest(
                data,
                lambda x: dist.cdf(x, *params),
            )

            # PDF curve for plotting
            x = np.linspace(data.min(), data.max(), 300)
            y = dist.pdf(x, *params)

            results.append(FitResult(
                distribution=name,
                params=params,
                aic=float(aic),
                ks_stat=float(ks_stat),
                ks_pvalue=float(ks_pvalue),
                fitted_pdf_x=x,
                fitted_pdf_y=y,
            ))
        except Exception:  # noqa: BLE001
            continue

    return sorted(results, key=lambda r: r.aic)


def probability_above(series: pd.Series, threshold: float) -> float:
    """P(X > threshold) estimated from the empirical distribution."""
    return float((series.dropna() > threshold).mean())


def probability_between(series: pd.Series, lo: float, hi: float) -> float:
    """P(lo < X < hi) from the empirical distribution."""
    data = series.dropna()
    return float(((data > lo) & (data < hi)).mean())


def percentile_lookup(series: pd.Series, value: float) -> float:
    """Return the percentile rank of *value* in *series* (0–100)."""
    data = series.dropna()
    return float(stats.percentileofscore(data, value, kind="rank"))


def distribution_moments(series: pd.Series) -> dict:
    """Return the first four central moments of *series*."""
    data = series.dropna()
    return {
        "mean":      float(data.mean()),
        "variance":  float(data.var()),
        "skewness":  float(stats.skew(data)),
        "kurtosis":  float(stats.kurtosis(data)),   # excess kurtosis
    }

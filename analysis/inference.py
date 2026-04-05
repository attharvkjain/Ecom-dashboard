"""
analysis/inference.py
---------------------
Statistical hypothesis tests:
  - Independent-samples t-test (Welch's)
  - One-way ANOVA
  - Mann-Whitney U (non-parametric alternative)
  - Chi-squared test of independence
  - Confidence interval estimation
Pure data functions; no Streamlit calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats as stats

from utils.helpers import cohens_d, confidence_interval


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class TTestResult:
    group_a:   str
    group_b:   str
    feature:   str
    t_stat:    float
    p_value:   float
    df:        float
    mean_a:    float
    mean_b:    float
    ci_diff:   tuple[float, float]   # 95% CI on difference of means
    cohens_d:  float
    effect:    str
    reject_h0: bool


@dataclass
class ANOVAResult:
    feature:   str
    groupby:   str
    f_stat:    float
    p_value:   float
    eta_sq:    float          # effect size (η²)
    groups:    dict[str, dict]  # per-group mean ± std
    reject_h0: bool


@dataclass
class ChiSqResult:
    var_a:     str
    var_b:     str
    chi2:      float
    p_value:   float
    dof:       int
    cramers_v: float
    reject_h0: bool


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def welch_ttest(
    df: pd.DataFrame,
    feature: str,
    groupby: str,
    group_a: str,
    group_b: str,
    alpha: float = 0.05,
) -> TTestResult:
    """
    Welch's independent t-test (unequal variances assumption).
    Tests: H₀: μ_A = μ_B  vs  H₁: μ_A ≠ μ_B
    """
    a = df.loc[df[groupby] == group_a, feature].dropna()
    b = df.loc[df[groupby] == group_b, feature].dropna()

    t, p = stats.ttest_ind(a, b, equal_var=False)
    df_t = (a.var() / len(a) + b.var() / len(b)) ** 2 / (
        (a.var() / len(a)) ** 2 / (len(a) - 1)
        + (b.var() / len(b)) ** 2 / (len(b) - 1)
    )

    # 95% CI on difference in means
    diff = a.mean() - b.mean()
    se_diff = np.sqrt(a.var() / len(a) + b.var() / len(b))
    t_crit = stats.t.ppf(0.975, df=df_t)
    ci = (diff - t_crit * se_diff, diff + t_crit * se_diff)

    d = cohens_d(a, b)
    from utils.helpers import interpret_cohens_d
    effect = interpret_cohens_d(d)

    return TTestResult(
        group_a=group_a, group_b=group_b, feature=feature,
        t_stat=float(t), p_value=float(p), df=float(df_t),
        mean_a=float(a.mean()), mean_b=float(b.mean()),
        ci_diff=(float(ci[0]), float(ci[1])),
        cohens_d=float(d), effect=effect,
        reject_h0=bool(p < alpha),
    )


def one_way_anova(
    df: pd.DataFrame,
    feature: str,
    groupby: str,
    alpha: float = 0.05,
) -> ANOVAResult:
    """
    One-way ANOVA: H₀ — all group means are equal.
    Computes η² (eta-squared) as the effect size measure.
    """
    groups = df.groupby(groupby)[feature].apply(lambda s: s.dropna().values)
    arrays = [g for g in groups if len(g) >= 2]
    f, p = stats.f_oneway(*arrays)

    # Eta-squared
    group_labels = [k for k, g in df.groupby(groupby)[feature] if len(g.dropna()) >= 2]
    grand_mean = df[feature].mean()
    ss_between = sum(
        len(df[df[groupby] == g][feature].dropna()) * (df[df[groupby] == g][feature].mean() - grand_mean) ** 2
        for g in group_labels
    )
    ss_total = ((df[feature].dropna() - grand_mean) ** 2).sum()
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0

    group_stats = {}
    for k, g in df.groupby(groupby)[feature]:
        gd = g.dropna()
        group_stats[str(k)] = {"mean": round(float(gd.mean()), 2),
                                "std":  round(float(gd.std()), 2),
                                "n":    int(len(gd))}

    return ANOVAResult(
        feature=feature, groupby=groupby,
        f_stat=float(f), p_value=float(p),
        eta_sq=eta_sq,
        groups=group_stats,
        reject_h0=bool(p < alpha),
    )


def mann_whitney(
    df: pd.DataFrame,
    feature: str,
    groupby: str,
    group_a: str,
    group_b: str,
    alpha: float = 0.05,
) -> dict:
    """
    Non-parametric Mann-Whitney U test.
    Appropriate when the normality assumption is violated.
    """
    a = df.loc[df[groupby] == group_a, feature].dropna()
    b = df.loc[df[groupby] == group_b, feature].dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    # Common language effect size r = Z / sqrt(N)
    n = len(a) + len(b)
    z = stats.norm.ppf(1 - p / 2)
    r = z / np.sqrt(n)
    return {
        "u_stat":   float(u),
        "p_value":  float(p),
        "r_effect": float(r),
        "reject_h0": bool(p < alpha),
    }


def chi_squared_test(
    df: pd.DataFrame,
    var_a: str,
    var_b: str,
    alpha: float = 0.05,
) -> ChiSqResult:
    """
    Pearson chi-squared test of independence between two categorical variables.
    Computes Cramér's V as the effect size.
    """
    ct = pd.crosstab(df[var_a], df[var_b])
    chi2, p, dof, _ = stats.chi2_contingency(ct)

    # Cramér's V
    n = ct.values.sum()
    min_dim = min(ct.shape) - 1
    v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0

    return ChiSqResult(
        var_a=var_a, var_b=var_b,
        chi2=float(chi2), p_value=float(p), dof=dof,
        cramers_v=v, reject_h0=bool(p < alpha),
    )


# ---------------------------------------------------------------------------
# Confidence interval helper
# ---------------------------------------------------------------------------

def group_confidence_intervals(
    df: pd.DataFrame,
    feature: str,
    groupby: str,
    level: float = 0.95,
) -> pd.DataFrame:
    """
    For each group in *groupby* compute mean and CI for *feature*.
    Returns a DataFrame suitable for a Plotly error-bar chart.
    """
    rows = []
    for label, group in df.groupby(groupby)[feature]:
        data = group.dropna()
        lo, hi = confidence_interval(data, level)
        rows.append({
            "group":     str(label),
            "mean":      float(data.mean()),
            "ci_lower":  lo,
            "ci_upper":  hi,
            "error":     (hi - lo) / 2,
            "n":         len(data),
        })
    return pd.DataFrame(rows)

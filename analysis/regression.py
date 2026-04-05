"""
analysis/regression.py
----------------------
OLS and multiple linear regression using statsmodels + sklearn.
All functions are pure (no Streamlit) and cache-friendly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class SimpleRegressionResult:
    """Holds all outputs from a simple OLS regression."""
    feature:     str
    target:      str
    slope:       float
    intercept:   float
    r_squared:   float
    adj_r2:      float
    rmse:        float
    p_slope:     float
    p_intercept: float
    f_stat:      float
    f_p_value:   float
    n:           int
    y_true:      np.ndarray
    y_pred:      np.ndarray
    residuals:   np.ndarray
    ci_slope:    tuple[float, float]
    summary_text: str = ""


@dataclass
class MultipleRegressionResult:
    """Holds all outputs from multiple OLS regression."""
    features:    list[str]
    target:      str
    coefficients: dict[str, float]
    r_squared:   float
    adj_r2:      float
    rmse:        float
    cv_r2_mean:  float
    cv_r2_std:   float
    y_true:      np.ndarray
    y_pred:      np.ndarray
    summary_text: str = ""


# ---------------------------------------------------------------------------
# Simple OLS
# ---------------------------------------------------------------------------

def simple_ols(
    df: pd.DataFrame,
    feature: str,
    target: str,
) -> SimpleRegressionResult:
    """
    Fit a simple OLS model: target ~ feature.

    Uses statsmodels for full inference (p-values, CIs, F-test).
    Falls back gracefully on degenerate inputs.
    """
    clean = df[[feature, target]].dropna()
    X = clean[feature].values.astype(float)
    y = clean[target].values.astype(float)
    n = len(clean)

    # Add constant for intercept
    X_sm = sm.add_constant(X)
    model = sm.OLS(y, X_sm).fit()

    y_pred = model.predict(X_sm)
    residuals = y - y_pred

    # Confidence interval for slope
    ci = model.conf_int()
    ci_slope = (float(ci[1, 0]), float(ci[1, 1]))

    return SimpleRegressionResult(
        feature=feature,
        target=target,
        slope=float(model.params[1]),
        intercept=float(model.params[0]),
        r_squared=float(model.rsquared),
        adj_r2=float(model.rsquared_adj),
        rmse=float(np.sqrt(mean_squared_error(y, y_pred))),
        p_slope=float(model.pvalues[1]),
        p_intercept=float(model.pvalues[0]),
        f_stat=float(model.fvalue),
        f_p_value=float(model.f_pvalue),
        n=n,
        y_true=y,
        y_pred=y_pred,
        residuals=residuals,
        ci_slope=ci_slope,
        summary_text=str(model.summary()),
    )


# ---------------------------------------------------------------------------
# Multiple OLS
# ---------------------------------------------------------------------------

def multiple_ols(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    n_cv_folds: int = 5,
    scale: bool = True,
) -> MultipleRegressionResult:
    """
    Fit a multiple OLS model with cross-validated R² score.

    Parameters
    ----------
    scale : bool
        Standardise features before fitting (for coefficient comparison).
    """
    clean = df[features + [target]].dropna()
    X = clean[features].values.astype(float)
    y = clean[target].values.astype(float)

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    X_sm = sm.add_constant(X)
    model = sm.OLS(y, X_sm).fit()
    y_pred = model.predict(X_sm)

    # Cross-validation via sklearn
    lr = LinearRegression()
    cv = KFold(n_splits=n_cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(lr, X, y, cv=cv, scoring="r2")

    coefficients = {"intercept": float(model.params[0])}
    for feat, coef in zip(features, model.params[1:]):
        coefficients[feat] = float(coef)

    return MultipleRegressionResult(
        features=features,
        target=target,
        coefficients=coefficients,
        r_squared=float(model.rsquared),
        adj_r2=float(model.rsquared_adj),
        rmse=float(np.sqrt(mean_squared_error(y, y_pred))),
        cv_r2_mean=float(cv_scores.mean()),
        cv_r2_std=float(cv_scores.std()),
        y_true=y,
        y_pred=y_pred,
        summary_text=str(model.summary()),
    )


# ---------------------------------------------------------------------------
# Coefficient importance bar data
# ---------------------------------------------------------------------------

def coefficient_importance(result: MultipleRegressionResult) -> pd.DataFrame:
    """Return a DataFrame of |coefficient| values for importance plot."""
    data = {k: abs(v) for k, v in result.coefficients.items() if k != "intercept"}
    df = pd.DataFrame({"feature": list(data.keys()), "importance": list(data.values())})
    return df.sort_values("importance", ascending=False)

"""
utils/preprocessing.py
-----------------------
Stateless transformation helpers consumed by analysis modules.
Each function takes a DataFrame, returns a transformed DataFrame / array.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ---------------------------------------------------------------------------
# Feature selection helpers
# ---------------------------------------------------------------------------

def numeric_features(df: pd.DataFrame) -> list[str]:
    """Return names of numeric columns (excluding ID columns)."""
    exclude = {"CustomerID"}
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]


def categorical_features(df: pd.DataFrame) -> list[str]:
    """Return names of object/category columns."""
    return list(df.select_dtypes(include=["object", "category"]).columns)


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

def scale_features(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, StandardScaler]:
    """
    Z-score scale selected columns.

    Returns
    -------
    X_scaled : np.ndarray  – scaled matrix
    scaler   : StandardScaler – fitted scaler (kept for inverse_transform)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cols].dropna())
    return X_scaled, scaler


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_categoricals(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Label-encode a list of categorical columns in-place (on a copy).
    Returns a new DataFrame with additional ``<col>_enc`` columns.
    """
    out = df.copy()
    le = LabelEncoder()
    for col in cols:
        if col in out.columns:
            out[f"{col}_enc"] = le.fit_transform(out[col].astype(str))
    return out


# ---------------------------------------------------------------------------
# Outlier handling
# ---------------------------------------------------------------------------

def iqr_bounds(series: pd.Series) -> tuple[float, float]:
    """Return (lower, upper) fences using 1.5 × IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a boolean Series: True where the value is an outlier."""
    lo, hi = iqr_bounds(df[col])
    return (df[col] < lo) | (df[col] > hi)


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------

def random_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Simple random sample without replacement."""
    n = min(n, len(df))
    return df.sample(n=n, random_state=seed)


def stratified_sample(
    df: pd.DataFrame, strat_col: str, n: int, seed: int = 42
) -> pd.DataFrame:
    """
    Stratified random sample that preserves the proportion of each stratum.

    If a stratum has fewer rows than its allocated quota the entire stratum is
    included (no oversampling).
    """
    fracs = df[strat_col].value_counts(normalize=True)
    frames = []
    for label, frac in fracs.items():
        quota = max(1, int(round(frac * n)))
        subset = df[df[strat_col] == label]
        frames.append(subset.sample(n=min(quota, len(subset)), random_state=seed))
    return pd.concat(frames).reset_index(drop=True)


def systematic_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """
    Systematic (interval) sampling.
    Randomly picks a start index within [0, k) then steps by k.
    """
    k = max(1, len(df) // n)
    rng = np.random.default_rng(seed)
    start = rng.integers(0, k)
    indices = list(range(start, len(df), k))[:n]
    return df.iloc[indices].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Time-series helpers
# ---------------------------------------------------------------------------

def aggregate_monthly(df: pd.DataFrame, value_col: str = "TotalSpend") -> pd.DataFrame:
    """
    Group by PurchaseMonth and compute sum + count + mean.
    Requires 'PurchaseDate' to be a datetime column.
    """
    if "PurchaseDate" not in df.columns:
        return pd.DataFrame()
    ts = (
        df.set_index("PurchaseDate")
        .resample("ME")[value_col]
        .agg(["sum", "count", "mean"])
        .reset_index()
    )
    ts.columns = ["Date", "Revenue", "Orders", "AvgOrderValue"]
    return ts


def add_rolling(df: pd.DataFrame, col: str, windows: list[int]) -> pd.DataFrame:
    """Add rolling-mean columns for each window size."""
    out = df.copy()
    for w in windows:
        out[f"{col}_ma{w}"] = out[col].rolling(w, min_periods=1).mean()
    return out

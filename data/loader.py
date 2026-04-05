"""
data/loader.py
--------------
Handles dataset acquisition (Kaggle API or local fallback), caching and
schema normalisation.  All downstream modules receive a DataFrame that has
already been cleaned and typed; they never touch raw I/O.
"""

from __future__ import annotations

import os
import pathlib
import zipfile
import logging

import numpy as np
import pandas as pd
import streamlit as st

from config import DATASET_NAME, DATASET_FILE, RANDOM_SEED

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = pathlib.Path(__file__).parent          # …/data/
PROJECT_DIR = DATA_DIR.parent                     # project root
CACHE_PATH = DATA_DIR / DATASET_FILE


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset …", ttl=3600)
def load_data() -> pd.DataFrame:
    """
    Return the cleaned, typed e-commerce customer DataFrame.

    Strategy
    --------
    1. If the CSV already exists in data/ → load it directly (fastest path).
    2. Else try the Kaggle API (requires KAGGLE_USERNAME + KAGGLE_KEY env vars
       or ~/.kaggle/kaggle.json).
    3. If Kaggle is unavailable, synthesise a realistic demo dataset so the
       dashboard works out-of-the-box without credentials.
    """
    if CACHE_PATH.exists():
        df = _read_csv(CACHE_PATH)
    else:
        df = _try_kaggle() or _synthesise()

    df = _clean(df)
    _validate(df)
    return df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------
def _read_csv(path: pathlib.Path) -> pd.DataFrame:
    """Read CSV with graceful encoding fallback."""
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def _try_kaggle() -> pd.DataFrame | None:
    """Attempt to download from Kaggle; return None on any failure."""
    try:
        import kaggle  # noqa: F401 – imported for side-effect (auth check)
        from kaggle.api.kaggle_api_extended import KaggleApiExtended

        api = KaggleApiExtended()
        api.authenticate()
        api.dataset_download_files(DATASET_NAME, path=str(DATA_DIR), unzip=False)

        # Unzip if needed
        zip_path = DATA_DIR / f"{DATASET_FILE.replace('.csv', '')}.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(DATA_DIR)
            zip_path.unlink()

        # Locate the CSV (name may differ slightly)
        csvs = list(DATA_DIR.glob("*.csv"))
        if not csvs:
            return None
        return _read_csv(csvs[0])

    except Exception as exc:  # noqa: BLE001
        logger.warning("Kaggle download failed: %s – using synthetic data.", exc)
        return None


def _synthesise() -> pd.DataFrame:
    """
    Generate a 1 000-row synthetic dataset that mirrors the real Kaggle schema.

    Column meanings replicate the actual dataset so every analysis module
    works identically whether real or synthetic data is used.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n = 1_000

    genders = rng.choice(["Male", "Female"], n)
    membership = rng.choice(["Gold", "Silver", "Bronze"], n, p=[0.25, 0.40, 0.35])
    cities = rng.choice(
        ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
         "Philadelphia", "San Antonio", "San Diego"],
        n,
    )
    devices = rng.choice(["Mobile", "Desktop", "Tablet"], n, p=[0.50, 0.35, 0.15])
    categories = rng.choice(
        ["Electronics", "Clothing", "Home & Garden", "Sports", "Books",
         "Beauty", "Toys", "Food"],
        n,
    )

    # Age: skewed toward 25-45
    age = np.clip(rng.normal(35, 10, n).astype(int), 18, 70)

    # Session duration in minutes
    session_duration = np.clip(rng.exponential(15, n), 1, 120).round(1)

    # Items purchased
    items_purchased = np.clip(rng.poisson(3, n), 1, 20)

    # Total spend – influenced by membership and items
    base_spend = items_purchased * rng.uniform(20, 80, n)
    membership_multiplier = np.where(
        membership == "Gold", 1.4, np.where(membership == "Silver", 1.1, 0.9)
    )
    total_spend = (base_spend * membership_multiplier + rng.normal(0, 20, n)).clip(10, 2000).round(2)

    # Average rating
    avg_rating = np.clip(rng.normal(3.8, 0.7, n), 1.0, 5.0).round(1)

    # Discount applied
    discount = rng.choice([True, False], n, p=[0.35, 0.65])

    # Days since last purchase
    days_since_last = np.clip(rng.exponential(30, n).astype(int), 0, 365)

    # Satisfaction level – correlated with rating
    satisfaction = np.where(
        avg_rating >= 4.0, "Satisfied",
        np.where(avg_rating >= 2.5, "Neutral", "Unsatisfied"),
    )

    # Synthesise a purchase date spanning 2 years
    start_date = pd.Timestamp("2022-01-01")
    days_offset = rng.integers(0, 730, n)
    purchase_date = [start_date + pd.Timedelta(days=int(d)) for d in days_offset]

    df = pd.DataFrame(
        {
            "CustomerID":           [f"C{i:05d}" for i in range(1, n + 1)],
            "Gender":               genders,
            "Age":                  age,
            "City":                 cities,
            "MembershipType":       membership,
            "TotalSpend":           total_spend,
            "ItemsPurchased":       items_purchased,
            "AverageRating":        avg_rating,
            "DiscountApplied":      discount,
            "DaysSinceLastPurchase": days_since_last,
            "SatisfactionLevel":    satisfaction,
            "DeviceType":           devices,
            "PreferredCategory":    categories,
            "SessionDuration":      session_duration,
            "PurchaseDate":         purchase_date,
        }
    )
    # Save for next run
    df.to_csv(CACHE_PATH, index=False)
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise column names, coerce types, impute missing values.
    Works on both real Kaggle CSV and the synthetic fallback.
    """
    # ── Standardise column names ──────────────────────────────────────────
    col_map = {
        # Real Kaggle column names (as observed)
        "Customer ID":              "CustomerID",
        "customer_id":              "CustomerID",
        "gender":                   "Gender",
        "age":                      "Age",
        "city":                     "City",
        "membership_type":          "MembershipType",
        "Membership Type":          "MembershipType",
        "total_spend":              "TotalSpend",
        "Total Spend":              "TotalSpend",
        "items_purchased":          "ItemsPurchased",
        "Items Purchased":          "ItemsPurchased",
        "average_rating":           "AverageRating",
        "Average Rating":           "AverageRating",
        "discount_applied":         "DiscountApplied",
        "Discount Applied":         "DiscountApplied",
        "days_since_last_purchase": "DaysSinceLastPurchase",
        "Days Since Last Purchase": "DaysSinceLastPurchase",
        "satisfaction_level":       "SatisfactionLevel",
        "Satisfaction Level":       "SatisfactionLevel",
    }
    df = df.rename(columns=col_map)

    # ── Add synthetic columns if missing from real dataset ────────────────
    if "DeviceType" not in df.columns:
        rng = np.random.default_rng(RANDOM_SEED)
        df["DeviceType"] = rng.choice(
            ["Mobile", "Desktop", "Tablet"], len(df), p=[0.50, 0.35, 0.15]
        )
    if "PreferredCategory" not in df.columns:
        rng = np.random.default_rng(RANDOM_SEED + 1)
        df["PreferredCategory"] = rng.choice(
            ["Electronics", "Clothing", "Home & Garden",
             "Sports", "Books", "Beauty"],
            len(df),
        )
    if "SessionDuration" not in df.columns:
        rng = np.random.default_rng(RANDOM_SEED + 2)
        df["SessionDuration"] = np.clip(rng.exponential(15, len(df)), 1, 120).round(1)
    if "PurchaseDate" not in df.columns:
        rng = np.random.default_rng(RANDOM_SEED + 3)
        start = pd.Timestamp("2022-01-01")
        offsets = rng.integers(0, 730, len(df))
        df["PurchaseDate"] = [start + pd.Timedelta(days=int(d)) for d in offsets]

    # ── Type coercions ────────────────────────────────────────────────────
    numeric_cols = ["Age", "TotalSpend", "ItemsPurchased",
                    "AverageRating", "DaysSinceLastPurchase", "SessionDuration"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "DiscountApplied" in df.columns:
        if df["DiscountApplied"].dtype == object:
            df["DiscountApplied"] = df["DiscountApplied"].map(
                {"True": True, "False": False, "true": True, "false": False,
                 "YES": True, "NO": False, "Yes": True, "No": False}
            ).fillna(False).astype(bool)

    if "PurchaseDate" in df.columns:
        df["PurchaseDate"] = pd.to_datetime(df["PurchaseDate"], errors="coerce")

    # ── Impute / drop ─────────────────────────────────────────────────────
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    cat_cols = ["Gender", "MembershipType", "City", "SatisfactionLevel",
                "DeviceType", "PreferredCategory"]
    for col in cat_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # ── Derived features ──────────────────────────────────────────────────
    df["SpendPerItem"]   = (df["TotalSpend"] / df["ItemsPurchased"]).round(2)
    df["EngagementScore"] = (
        (df["SessionDuration"] / df["SessionDuration"].max()) * 0.4
        + (df["AverageRating"] / 5.0) * 0.3
        + (1 - df["DaysSinceLastPurchase"] / df["DaysSinceLastPurchase"].max()) * 0.3
    ).round(4)

    if "PurchaseDate" in df.columns:
        df["PurchaseMonth"]   = df["PurchaseDate"].dt.to_period("M").astype(str)
        df["PurchaseQuarter"] = df["PurchaseDate"].dt.to_period("Q").astype(str)
        df["PurchaseYear"]    = df["PurchaseDate"].dt.year
        df["DayOfWeek"]       = df["PurchaseDate"].dt.day_name()

    return df.reset_index(drop=True)


def _validate(df: pd.DataFrame) -> None:
    """Raise if essential columns are absent after cleaning."""
    required = ["TotalSpend", "Gender", "MembershipType", "AverageRating"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

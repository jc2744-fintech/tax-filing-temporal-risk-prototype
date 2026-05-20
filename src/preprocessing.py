"""Preprocessing and temporal feature construction."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STATIC_FEATURES = [
    "industry",
    "revenue",
    "deductions",
    "payroll",
    "related_party_txn",
    "tax_paid",
    "filing_delay_days",
    "amended_return",
]

TEMPORAL_FEATURES = [
    "revenue_yoy_change",
    "deduction_ratio_yoy_change",
    "tax_ratio_yoy_change",
    "related_party_ratio_yoy_change",
    "expense_pressure_change",
]


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable current-year ratio features."""
    out = df.copy()
    revenue = out["revenue"].replace(0, np.nan)
    out["deduction_ratio"] = out["deductions"] / revenue
    out["tax_ratio"] = out["tax_paid"] / revenue
    out["related_party_ratio"] = out["related_party_txn"] / revenue
    out["payroll_ratio"] = out["payroll"] / revenue
    out["expense_pressure"] = (out["deductions"] + out["payroll"]) / revenue
    return out.replace([np.inf, -np.inf], np.nan)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create year-over-year behavioral change features by company."""
    out = add_ratio_features(df)
    out = out.sort_values(["company_id", "year"]).copy()
    group = out.groupby("company_id", sort=False)

    out["revenue_yoy_change"] = group["revenue"].pct_change()
    out["deduction_ratio_yoy_change"] = group["deduction_ratio"].diff()
    out["tax_ratio_yoy_change"] = group["tax_ratio"].diff()
    out["related_party_ratio_yoy_change"] = group["related_party_ratio"].diff()
    out["expense_pressure_change"] = group["expense_pressure"].diff()

    temporal_cols = TEMPORAL_FEATURES
    out[temporal_cols] = out[temporal_cols].fillna(0.0)
    return out


def get_feature_sets() -> tuple[list[str], list[str]]:
    """Return baseline and improved feature lists."""
    ratio_features = ["deduction_ratio", "tax_ratio", "related_party_ratio", "payroll_ratio", "expense_pressure"]
    baseline_features = STATIC_FEATURES + ratio_features
    improved_features = baseline_features + TEMPORAL_FEATURES
    return baseline_features, improved_features


def build_preprocessor(feature_names: Iterable[str]) -> ColumnTransformer:
    """Build a preprocessing transformer for mixed categorical/numeric data."""
    feature_names = list(feature_names)
    categorical = [f for f in feature_names if f == "industry"]
    numeric = [f for f in feature_names if f not in categorical]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric),
            ("cat", categorical_pipeline, categorical),
        ]
    )


def temporal_train_test_split(df: pd.DataFrame, test_year: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by year so that evaluation is performed on the newest period."""
    if test_year is None:
        test_year = int(df["year"].max())
    train = df[df["year"] < test_year].copy()
    test = df[df["year"] == test_year].copy()
    return train, test

"""Improved temporal risk scoring model."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_temporal_model(feature_names: list[str]) -> Pipeline:
    """Build the improved model with temporal behavior features.

    A random forest is used because it handles nonlinear interactions in tabular
    data while remaining lightweight enough for a laptop-scale prototype.
    """
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(feature_names)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=8,
                    min_samples_leaf=8,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

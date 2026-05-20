"""Baseline static risk scoring model."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_baseline_model(feature_names: list[str]) -> Pipeline:
    """Build a logistic-regression baseline using static filing features."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(feature_names)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ]
    )

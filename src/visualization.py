"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_roc_curve(y_true, score_map: dict[str, np.ndarray], output_path: str | Path) -> None:
    """Save a ROC curve comparing models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in score_map.items():
        RocCurveDisplay.from_predictions(y_true, scores, name=name, ax=ax)
    ax.set_title("ROC curve: temporal risk scoring")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_precision_recall_curve(y_true, score_map: dict[str, np.ndarray], output_path: str | Path) -> None:
    """Save a precision-recall curve comparing models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in score_map.items():
        PrecisionRecallDisplay.from_predictions(y_true, scores, name=name, ax=ax)
    ax.set_title("Precision-recall curve: rare high-risk filings")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names: list[str], output_path: str | Path, top_n: int = 15) -> None:
    """Plot feature importances for the improved random-forest model."""
    preprocessor = model.named_steps["preprocess"]
    classifier = model.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out(feature_names)
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({"feature": transformed_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance_df["feature"][::-1], importance_df["importance"][::-1])
    ax.set_xlabel("Importance")
    ax.set_title("Top temporal model features")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

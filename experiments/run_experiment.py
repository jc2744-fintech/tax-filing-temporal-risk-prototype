"""Run the reproducible temporal tax filing risk experiment."""

from __future__ import annotations

from pathlib import Path
import sys

# Allow running as: python experiments/run_experiment.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import GeneratorConfig, generate_synthetic_filings
from src.evaluation import evaluate_predictions, save_metrics
from src.model import build_temporal_model
from src.preprocessing import add_temporal_features, get_feature_sets, temporal_train_test_split
from src.visualization import plot_feature_importance, plot_precision_recall_curve, plot_roc_curve


def main() -> None:
    """Generate data, train models, evaluate, and save outputs."""
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    raw = generate_synthetic_filings(GeneratorConfig(n_companies=1200, n_years=5, random_state=42))
    data = add_temporal_features(raw)
    train, test = temporal_train_test_split(data)

    baseline_features, improved_features = get_feature_sets()

    X_train_base = train[baseline_features]
    X_test_base = test[baseline_features]
    X_train_improved = train[improved_features]
    X_test_improved = test[improved_features]
    y_train = train["high_risk"].to_numpy()
    y_test = test["high_risk"].to_numpy()

    baseline = build_baseline_model(baseline_features)
    improved = build_temporal_model(improved_features)

    baseline.fit(X_train_base, y_train)
    improved.fit(X_train_improved, y_train)

    baseline_scores = baseline.predict_proba(X_test_base)[:, 1]
    improved_scores = improved.predict_proba(X_test_improved)[:, 1]

    metrics = {
        "data_summary": {
            "rows": int(len(data)),
            "companies": int(data["company_id"].nunique()),
            "train_years": sorted(train["year"].unique().tolist()),
            "test_year": int(test["year"].iloc[0]),
            "train_high_risk_rate": float(train["high_risk"].mean()),
            "test_high_risk_rate": float(test["high_risk"].mean()),
        },
        "baseline_static_logistic_regression": evaluate_predictions(y_test, baseline_scores),
        "improved_temporal_random_forest": evaluate_predictions(y_test, improved_scores),
    }
    save_metrics(metrics, output_dir / "metrics.json")

    score_map = {
        "Baseline static LR": baseline_scores,
        "Improved temporal RF": improved_scores,
    }
    plot_roc_curve(y_test, score_map, output_dir / "roc_curve.png")
    plot_precision_recall_curve(y_test, score_map, output_dir / "precision_recall_curve.png")
    plot_feature_importance(improved, improved_features, output_dir / "feature_importance.png")

    print("Experiment complete. Metrics saved to outputs/metrics.json")
    print(f"Baseline ROC-AUC: {metrics['baseline_static_logistic_regression']['roc_auc']:.3f}")
    print(f"Improved ROC-AUC: {metrics['improved_temporal_random_forest']['roc_auc']:.3f}")
    print(f"Baseline Average Precision: {metrics['baseline_static_logistic_regression']['average_precision']:.3f}")
    print(f"Improved Average Precision: {metrics['improved_temporal_random_forest']['average_precision']:.3f}")


if __name__ == "__main__":
    main()

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import GeneratorConfig, generate_synthetic_filings
from src.preprocessing import add_temporal_features, get_feature_sets, temporal_train_test_split
from src.baseline import build_baseline_model


def test_generator_shape_and_target():
    df = generate_synthetic_filings(GeneratorConfig(n_companies=20, n_years=3, random_state=7))
    assert len(df) == 60
    assert "high_risk" in df.columns
    assert set(df["high_risk"].unique()).issubset({0, 1})


def test_temporal_features_exist():
    df = generate_synthetic_filings(GeneratorConfig(n_companies=10, n_years=3, random_state=8))
    out = add_temporal_features(df)
    _, improved = get_feature_sets()
    for col in improved:
        assert col in out.columns


def test_baseline_pipeline_fits_small_data():
    df = generate_synthetic_filings(GeneratorConfig(n_companies=80, n_years=4, random_state=12))
    df = add_temporal_features(df)
    train, _ = temporal_train_test_split(df)
    baseline_features, _ = get_feature_sets()
    model = build_baseline_model(baseline_features)
    model.fit(train[baseline_features], train["high_risk"])
    preds = model.predict_proba(train[baseline_features].head(5))[:, 1]
    assert len(preds) == 5
    assert ((preds >= 0) & (preds <= 1)).all()

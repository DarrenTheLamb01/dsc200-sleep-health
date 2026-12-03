"""End-to-end checks on the real Kaggle CSV and the saved model.

These are skipped on a fresh clone. To enable them:
    1. put the CSV at data/sleep_health_dataset.csv
    2. run: python -m src.models.train
"""
from pathlib import Path

import numpy as np
import pytest

from src.data.pipeline import clean_data, load_data, split_data
from src.models import model as M
from src.models.features import CLASS_ORDER, FEATURES, TARGET
from src.models.model import evaluate, load_model, predict_with_explanation

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "sleep_health_dataset.csv"
MODEL = ROOT / "models" / "sleep_risk_model.joblib"

needs_data = pytest.mark.skipif(not CSV.exists(), reason="Kaggle CSV not in data/")
needs_model = pytest.mark.skipif(
    not (CSV.exists() and MODEL.exists()),
    reason="needs the CSV and a trained model (python -m src.models.train)",
)


@pytest.fixture(scope="module")
def splits():
    df = clean_data(load_data(CSV))
    return split_data(df, TARGET, 42)


@needs_data
def test_real_csv_loads_cleans_and_splits(splits):
    train_df, val_df, test_df = splits
    assert len(train_df) + len(val_df) + len(test_df) >= 90_000
    assert len(train_df) > 4 * len(val_df)  # roughly 70 / 15 / 15
    for part in splits:
        assert set(FEATURES) <= set(part.columns)
        assert part[TARGET].notna().all()
        assert set(part[TARGET]) == set(CLASS_ORDER)


@needs_model
def test_nfr1_saved_model_meets_quality_targets_on_test_set(splits):
    """NFR-1: macro-F1 >= 0.80 and recall >= 0.75 for Moderate and Severe."""
    metrics = evaluate(load_model(MODEL), splits[2])
    assert metrics["macro_f1"] >= 0.80
    assert metrics["recall_moderate"] >= 0.75
    assert metrics["recall_severe"] >= 0.75


@needs_data
def test_nfr2_same_data_and_seed_give_same_split_and_same_model(splits, monkeypatch):
    """NFR-2: the split and the trained model are reproducible."""
    again = split_data(clean_data(load_data(CSV)), TARGET, 42)
    for first, second in zip(splits, again):
        assert list(first.index) == list(second.index)

    # One hyperparameter setting keeps this fast; the seed handling is the same.
    monkeypatch.setattr(M, "PARAM_GRID", [{"learning_rate": 0.1, "max_leaf_nodes": 31}])
    sample = splits[0].sample(8000, random_state=0)
    val = splits[1].head(2000)
    a, b = M.train(sample, val), M.train(sample, val)
    np.testing.assert_array_equal(a.predict_proba(val), b.predict_proba(val))


@needs_model
def test_real_model_scores_a_stressed_short_sleeper_above_a_rested_one():
    model = load_model(MODEL)
    stressed = {"stress_score": 9.0, "sleep_duration_hrs": 4.0, "caffeine_mg_before_bed": 300.0}
    rested = {"stress_score": 1.0, "sleep_duration_hrs": 8.0, "caffeine_mg_before_bed": 0.0}
    hi = predict_with_explanation(model, stressed)
    lo = predict_with_explanation(model, rested)
    assert hi["risk_score"] > lo["risk_score"]
    assert hi["predicted_class"] in CLASS_ORDER

"""Unit tests for NFR-2 (reproducibility): same data + same seed -> same model."""
import numpy as np
import pytest

from conftest import make_synthetic_df
from src.models import model as M


def test_training_twice_on_same_data_gives_identical_predictions(monkeypatch):
    monkeypatch.setattr(M, "PARAM_GRID", [{"learning_rate": 0.1, "max_leaf_nodes": 15}])
    train_df = make_synthetic_df(600, seed=0)
    val_df = make_synthetic_df(200, seed=1)

    first = M.train(train_df, val_df)
    second = M.train(train_df, val_df)

    np.testing.assert_array_equal(first.predict_proba(val_df), second.predict_proba(val_df))
    assert first.params == second.params
    assert first.baseline == second.baseline


def test_reloaded_model_makes_identical_predictions_and_explanations(tiny_model, tmp_path):
    person = make_synthetic_df(1, seed=9).iloc[0].to_dict()
    path = M.save_model(tiny_model, tmp_path / "m.joblib")
    reloaded = M.load_model(path)

    before = M.predict_with_explanation(tiny_model, person)
    after = M.predict_with_explanation(reloaded, person)
    assert after["risk_score"] == pytest.approx(before["risk_score"])
    assert after["top_factors"] == before["top_factors"]
    assert after["predicted_class"] == before["predicted_class"]

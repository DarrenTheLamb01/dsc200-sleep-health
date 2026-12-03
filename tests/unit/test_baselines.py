"""Unit tests for src/models/baselines.py, on synthetic data (no CSV needed)."""
import pandas as pd
import pytest

from conftest import make_synthetic_df
from src.models import baselines as B
from src.models import model as M


@pytest.fixture(scope="module")
def table():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "PARAM_GRID", [{"learning_rate": 0.1, "max_leaf_nodes": 15}])
        return B.compare_models(
            make_synthetic_df(600, 10),
            make_synthetic_df(200, 11),
            make_synthetic_df(300, 12),
            rf_trees=20,
        )


def test_compare_models_has_every_model_and_metric(table):
    assert list(table.index) == [
        "Most frequent class",
        "Logistic regression",
        "Random forest",
        "Gradient boosting (chosen)",
    ]
    assert list(table.columns) == B.REPORT_METRICS


def test_metrics_are_probabilities(table):
    values = table.to_numpy().ravel()
    assert ((values >= 0) & (values <= 1)).all()


def test_every_real_model_beats_most_frequent_baseline(table):
    floor = table.loc["Most frequent class", "macro_f1"]
    for name in ["Logistic regression", "Random forest", "Gradient boosting (chosen)"]:
        assert table.loc[name, "macro_f1"] > floor


def test_most_frequent_baseline_is_chance_level(table):
    # Predicting one class for everyone gets recall 1 on that class and 0 on
    # the other three, so balanced accuracy is exactly 1/4, whatever the data.
    assert table.loc["Most frequent class", "balanced_accuracy"] == pytest.approx(0.25)


def test_markdown_table_format():
    df = pd.DataFrame({"a": [0.12345], "b": ["x"]}, index=pd.Index(["row"], name="model"))
    lines = B.markdown_table(df, digits=2).splitlines()
    assert lines[0] == "| model | a | b |"
    assert lines[1] == "|---|---|---|"
    assert lines[2] == "| row | 0.12 | x |"

"""Unit tests for the chart builders in src/app/app.py."""
from types import SimpleNamespace

import pandas as pd
import pytest

from src.models.features import CLASS_ORDER, FEATURES, TARGET


def test_probability_chart_has_one_bar_per_class_in_severity_order(app_module):
    probs = {"Healthy": 0.7, "Mild": 0.2, "Moderate": 0.07, "Severe": 0.03}
    fig = app_module.probability_chart(probs)

    bar = fig.data[0]
    assert list(bar.x) == CLASS_ORDER
    assert list(bar.y) == pytest.approx([70.0, 20.0, 7.0, 3.0])


def test_probability_chart_treats_missing_class_as_zero(app_module):
    fig = app_module.probability_chart({"Healthy": 1.0})
    assert list(fig.data[0].y) == pytest.approx([100.0, 0.0, 0.0, 0.0])


def test_factors_chart_colors_by_sign_and_uses_readable_labels(app_module):
    factors = [("stress_score", 0.12), ("sleep_duration_hrs", -0.05)]
    fig = app_module.factors_chart(factors)

    bar = fig.data[0]
    # The chart reverses the list so the biggest factor is drawn on top.
    assert list(bar.y) == ["Sleep duration (hours)", "Stress score"]
    assert list(bar.x) == pytest.approx([-5.0, 12.0])
    assert bar.marker.color[0] != bar.marker.color[1]
    assert bar.orientation == "h"


def test_dataset_distribution_chart(app_module):
    df = pd.DataFrame({
        TARGET: ["Healthy", "Healthy", "Mild", "Moderate"]
    })

    fig = app_module.dataset_distribution_chart(df)

    bar = fig.data[0]
    assert list(bar.x) == CLASS_ORDER
    assert list(bar.y) == pytest.approx([50.0, 25.0, 25.0, 0.0])


def test_dataset_distribution_percentages_sum_to_100(app_module):
    df = pd.DataFrame({TARGET: CLASS_ORDER})
    fig = app_module.dataset_distribution_chart(df)

    assert sum(fig.data[0].y) == pytest.approx(100.0)


def test_feature_importance_chart(app_module, tiny_model, monkeypatch):
    df = pd.DataFrame({
        f: [tiny_model.baseline[f]] * 4 for f in FEATURES
    })
    df[TARGET] = CLASS_ORDER

    monkeypatch.setattr(
        app_module,
        "global_feature_importance",
        lambda *args, **kwargs: {
            feature: float(i)
            for i, feature in enumerate(FEATURES)
        },
    )

    fig = app_module.feature_importance_chart(tiny_model, df)

    bar = fig.data[0]
    assert len(bar.x) == 10
    assert len(bar.y) == 10
    assert bar.orientation == "h"
    assert list(bar.x) == list(range(len(FEATURES) - 10, len(FEATURES)))
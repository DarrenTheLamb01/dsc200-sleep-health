"""Unit tests for src/benchmark.py: the dataset it builds must be the size asked."""
import pandas as pd
import pytest

from conftest import make_synthetic_df
from src import benchmark as B
from src.data.pipeline import clean_data


@pytest.fixture(scope="module")
def base():
    df = make_synthetic_df(500, seed=2)
    df["person_id"] = range(1, len(df) + 1)
    return df


def test_same_size_returns_the_data_unchanged(base):
    out = B.make_dataset(base, len(base))
    pd.testing.assert_frame_equal(out, base)


def test_smaller_size_is_a_subset_of_the_rows(base):
    out = B.make_dataset(base, 100)
    assert len(out) == 100
    assert set(out["person_id"]) <= set(base["person_id"])


def test_larger_size_survives_cleaning_at_full_size(base):
    """Resampled rows must not be dropped as duplicates, or the benchmark
    would quietly measure a smaller dataset than it claims."""
    out = B.make_dataset(base, 5_000)
    assert len(out) == 5_000
    assert len(clean_data(out)) == 5_000


def test_make_dataset_is_deterministic(base):
    a = B.make_dataset(base, 2_000, seed=1)
    b = B.make_dataset(base, 2_000, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_render_reports_budget_verdicts():
    steps = {s: 0.5 for s in B.STEP_ORDER}
    steps["train"] = 999.0  # over its budget
    steps["rows after cleaning"] = float(B.REAL_SIZE)
    other = {**steps, "train": 1.0}
    text = B.render({10_000: other, B.REAL_SIZE: steps})
    assert "| train | 180 | 999.000 | NO |" in text
    assert "| predict (one click) | 1 | 0.500 | yes |" in text

"""Unit tests for validate_data, using deliberately bad data.

Uses small synthetic data, so the tests do not need the Kaggle CSV.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import pipeline as P
from src.models.features import (
    CATEGORICAL_FEATURES,
    CLASS_ORDER,
    NUMERIC_FEATURES,
    TARGET,
)

CATEGORIES = {
    "gender": ["Female", "Male", "Other"],
    "occupation": ["Student", "Nurse", "Retired"],
    "chronotype": ["Morning", "Neutral", "Evening"],
    "mental_health_condition": ["Healthy", "Anxiety", "Depression", "Both"],
    "day_type": ["Weekday", "Weekend"],
}


def _good(n: int = 40) -> pd.DataFrame:
    """Valid data: numeric columns sit mid-range, labels cycle through all classes."""
    df = pd.DataFrame(index=range(n))
    for col in NUMERIC_FEATURES:
        lo, hi = P.VALID_RANGES.get(col, (0, 1))
        df[col] = (lo + hi) / 2
    for col in CATEGORICAL_FEATURES:
        df[col] = [CATEGORIES[col][i % len(CATEGORIES[col])] for i in range(n)]
    df[TARGET] = [CLASS_ORDER[i % 4] for i in range(n)]
    return df


def _error(df) -> str:
    with pytest.raises(ValueError) as exc:
        P.validate_data(df)
    return str(exc.value)


def test_good_data_passes_and_is_returned_unchanged():
    df = _good()
    out = P.validate_data(df)
    pd.testing.assert_frame_equal(out, df)


def test_missing_required_feature_column():
    msg = _error(_good().drop(columns=["stress_score"]))
    assert "missing required columns" in msg and "stress_score" in msg


def test_missing_target_column():
    msg = _error(_good().drop(columns=[TARGET]))
    assert "missing required columns" in msg and TARGET in msg


def test_non_numeric_column():
    df = _good()
    df["stress_score"] = "high"
    msg = _error(df)
    assert "must be numeric" in msg and "stress_score" in msg


def test_numbers_stored_as_text_are_rejected():
    df = _good()
    df["age"] = df["age"].astype(str)
    assert "age" in _error(df)


def test_unknown_class_label():
    df = _good()
    df.loc[0, TARGET] = "Critical"
    msg = _error(df)
    assert "unknown" in msg and "Critical" in msg


def test_leftover_missing_feature_value():
    df = _good()
    df.loc[3, "caffeine_mg_before_bed"] = np.nan
    df.loc[4, "gender"] = np.nan
    msg = _error(df)
    assert "missing values" in msg
    assert "caffeine_mg_before_bed" in msg and "gender" in msg


def test_missing_target_value():
    df = _good()
    df.loc[0, TARGET] = np.nan
    assert TARGET in _error(df)


def test_out_of_range_value():
    df = _good()
    df.loc[0, "sleep_duration_hrs"] = 30
    df.loc[1, "heart_rate_resting_bpm"] = 3
    msg = _error(df)
    assert "sleep_duration_hrs" in msg and "heart_rate_resting_bpm" in msg
    assert "outside" in msg


def test_all_problems_are_reported_together():
    df = _good().drop(columns=["age"])
    df.loc[0, TARGET] = "Critical"
    df.loc[1, "stress_score"] = np.nan
    msg = _error(df)
    assert "age" in msg and "Critical" in msg and "stress_score" in msg


def test_clean_then_validate_accepts_fixable_data():
    df = _good()
    df.loc[0, TARGET] = "Mild "            # stray whitespace
    df.loc[1, "caffeine_mg_before_bed"] = -5  # out of range
    df.loc[2, TARGET] = np.nan             # row is dropped by clean_data
    P.validate_data(P.clean_data(df))


def test_clean_then_validate_still_rejects_unfixable_data():
    df = _good()
    df.loc[0, "bmi"] = np.nan  # clean_data leaves missing feature values alone
    with pytest.raises(ValueError, match="bmi"):
        P.validate_data(P.clean_data(df))
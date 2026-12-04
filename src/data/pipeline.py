"""Data loading, cleaning, validation, and splitting for the sleep risk project.

Which columns the model uses lives in src/models/features.py, and this module
reads that list (it does not keep its own copy). It does NOT drop
model-excluded columns. It does not impute or scale: the model's sklearn
Pipeline (src/models/model.py) scales numeric columns and one-hot encodes
categorical ones, fit on the training split only. There is no imputer, because
HistGradientBoostingClassifier handles missing values natively.
"""
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.features import CLASS_ORDER, FEATURES, NUMERIC_FEATURES, TARGET

ID_COLUMN = "person_id"

# Physically plausible bounds (not fitted to the data). Values outside a bound
# are clipped to it. Chosen so valid values in the dataset are never altered.
VALID_RANGES = {
    "age": (0, 120),
    "bmi": (10, 70),
    "sleep_duration_hrs": (0, 24),
    "sleep_quality_score": (1, 10),
    "rem_percentage": (0, 100),
    "deep_sleep_percentage": (0, 100),
    "sleep_latency_mins": (0, 600),
    "wake_episodes_per_night": (0, 50),
    "caffeine_mg_before_bed": (0, 2000),
    "alcohol_units_before_bed": (0, 50),
    "screen_time_before_bed_mins": (0, 1440),
    "steps_that_day": (0, 100000),
    "nap_duration_mins": (0, 1440),
    "stress_score": (1, 10),
    "work_hours_that_day": (0, 24),
    "heart_rate_resting_bpm": (25, 220),
    "room_temperature_celsius": (-10, 50),
    "weekend_sleep_diff_hrs": (-24, 24),
    "cognitive_performance_score": (0, 100),
}


def load_data(path) -> pd.DataFrame:
    """Read the raw CSV and return a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download the CSV from the Kaggle "
            "link in the README and place it in the top-level data/ folder."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of df.

    1. Strip whitespace from column names and text values.
    2. Drop rows with a missing target (unusable for training).
    3. Drop duplicate rows, ignoring the ID column.
    4. Clip numeric columns to VALID_RANGES (outlier handling). The target
       and ID are never modified.

    Missing feature values are left as they are: the model has no imputer, and
    its gradient-boosting classifier handles missing values natively. Call
    validate_data afterwards if you want leftover missing values to be an error.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].str.strip()

    if TARGET in df.columns:
        df = df.dropna(subset=[TARGET])

    dedupe_cols = [c for c in df.columns if c != ID_COLUMN]
    df = df.drop_duplicates(subset=dedupe_cols)

    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Check that df is fit for training; raise ValueError listing every problem.

    Checks, on the columns the model needs (FEATURES plus the target):
      1. every required column is present
      2. numeric features have a numeric dtype
      3. the target contains only known class labels (CLASS_ORDER)
      4. no missing values are left
      5. numeric values are inside VALID_RANGES

    Meant to run after clean_data (which fixes ranges and drops rows with a
    missing target). Returns df unchanged so calls can be chained. The dataset
    is a single CSV, so there are no joins to check.
    """
    problems = []
    required = FEATURES + [TARGET]

    absent = [c for c in required if c not in df.columns]
    if absent:
        problems.append(f"missing required columns: {absent}")
    present = [c for c in required if c in df.columns]

    non_numeric = [
        c
        for c in NUMERIC_FEATURES
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        problems.append(f"columns that must be numeric but are not: {non_numeric}")

    if TARGET in df.columns:
        unknown = sorted(set(df[TARGET].dropna().unique()) - set(CLASS_ORDER), key=str)
        if unknown:
            problems.append(
                f"unknown {TARGET} labels {unknown[:5]}; expected {CLASS_ORDER}"
            )

    missing = df[present].isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        problems.append(f"missing values left in: {missing.to_dict()}")

    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            n_bad = int(((df[col] < lo) | (df[col] > hi)).sum())
            if n_bad:
                problems.append(f"{col}: {n_bad} value(s) outside [{lo}, {hi}]")

    if problems:
        raise ValueError(
            "Data validation failed:\n  - " + "\n  - ".join(problems)
        )
    return df


def split_data(
    df: pd.DataFrame, target: str, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split. Returns (train, val, test).

    Uses the same two-step calls as train.py's fallback, so the same seed
    gives identical rows. Original indices are preserved.
    """
    train_df, rest = train_test_split(
        df, test_size=0.30, stratify=df[target], random_state=seed
    )
    val_df, test_df = train_test_split(
        rest, test_size=0.50, stratify=rest[target], random_state=seed
    )
    return train_df, val_df, test_df
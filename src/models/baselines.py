"""Compare the chosen model against simpler baselines on the same split.

Every model sees the same features (src/models/features.py), the same
preprocessing, and the same 70/15/15 split, and is scored with evaluate().

Usage:
    python -m src.models.baselines [--data PATH]
"""
import argparse
from typing import Dict, List

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.features import FEATURES, TARGET, build_preprocessor
from src.models.model import SEED, SleepRiskModel, _baseline, evaluate, train
from src.models.train import DEFAULT_DATA_PATH, load_splits

REPORT_METRICS = ["macro_f1", "accuracy", "balanced_accuracy", "recall_severe"]


def baseline_pipelines(rf_trees: int = 300) -> Dict[str, Pipeline]:
    """Unfitted baseline pipelines, keyed by display name."""
    classifiers = {
        "Most frequent class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=rf_trees,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    }
    return {
        name: Pipeline([("pre", build_preprocessor()), ("clf", clf)])
        for name, clf in classifiers.items()
    }


def compare_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rf_trees: int = 300,
) -> pd.DataFrame:
    """Fit each baseline and the chosen model, and score all of them on test_df.

    Returns one row per model with the metrics in REPORT_METRICS.
    """
    rows: List[Dict[str, float]] = []
    for name, pipe in baseline_pipelines(rf_trees).items():
        pipe.fit(train_df[FEATURES], train_df[TARGET])
        # Wrap in SleepRiskModel so evaluate() scores every model the same way.
        wrapped = SleepRiskModel(
            pipeline=pipe, params={}, baseline=_baseline(train_df), val_macro_f1=float("nan")
        )
        rows.append({"model": name, **evaluate(wrapped, test_df)})

    chosen = train(train_df, val_df)
    rows.append({"model": "Gradient boosting (chosen)", **evaluate(chosen, test_df)})

    return pd.DataFrame(rows).set_index("model")[REPORT_METRICS]


def markdown_table(df: pd.DataFrame, digits: int = 3) -> str:
    """Format a DataFrame (index = first column) as a Markdown table."""
    headers = [df.index.name or ""] + [str(c) for c in df.columns]

    def fmt(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    args = parser.parse_args()

    train_df, val_df, test_df = load_splits(args.data)
    table = compare_models(train_df, val_df, test_df)
    print(f"Test set ({len(test_df)} rows):\n")
    print(markdown_table(table))


if __name__ == "__main__":
    main()

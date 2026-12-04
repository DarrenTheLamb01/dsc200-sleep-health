"""Measure how the main pipeline steps scale with data size.

Usage:
    python -m src.benchmark [--data PATH] [--sizes N [N ...]] [--out PATH]

For each size N the script builds an N-row dataset from the real CSV, writes it
to a temporary CSV, then times the same functions the project uses: load,
clean, split, train, evaluate, global feature importance, and one prediction.

Sizes below the real dataset are a random subset of it. Sizes above it are
resampled with replacement, with a little noise added to `bmi` so the rows are
not exact duplicates (clean_data drops duplicates, which would shrink the data
and hide the cost we want to measure). Larger sizes are therefore synthetic
extrapolations of the real data, not new real people.
"""
import argparse
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.pipeline import clean_data, load_data, split_data, validate_data
from src.models import model as M
from src.models.features import FEATURES, TARGET

DEFAULT_DATA = "data/sleep_health_dataset.csv"
DEFAULT_OUT = "benchmarks/results.md"
DEFAULT_SIZES = [10_000, 100_000, 1_000_000]
REAL_SIZE = 100_000  # the budget is judged at the size of the real dataset

# Performance budget, checked at REAL_SIZE. Chosen from how the app is used:
# a person waits for one click, but data prep and training run offline.
BUDGETS = {
    "load + clean + validate + split": 10.0,  # seconds, offline
    "train": 180.0,                # seconds, offline, 3 hyperparameter settings
    "predict (one click)": 1.0,    # seconds, interactive
}


def make_dataset(base: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Return an n-row dataset built from `base` (see module docstring)."""
    if n == len(base):
        return base.copy()
    if n < len(base):
        return base.sample(n=n, random_state=seed).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    out = base.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)
    out["bmi"] = out["bmi"] * (1 + rng.normal(0, 0.005, size=n))
    if "person_id" in out.columns:
        out["person_id"] = np.arange(1, n + 1)
    return out


def timed(fn: Callable, *args, **kwargs) -> Tuple[float, object]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return time.perf_counter() - start, result


def run_size(base: pd.DataFrame, n: int) -> Dict[str, float]:
    """Time every step at size n. Returns {step: seconds} plus row counts."""
    df = make_dataset(base, n)
    times: Dict[str, float] = {}

    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "data.csv"
        df.to_csv(csv, index=False)
        t_load, raw = timed(load_data, csv)
    t_clean, cleaned = timed(clean_data, raw)
    t_valid, _ = timed(validate_data, cleaned)
    t_split, (train_df, val_df, test_df) = timed(split_data, cleaned, TARGET, 42)
    times["load"], times["clean"] = t_load, t_clean
    times["validate"], times["split"] = t_valid, t_split
    times["load + clean + validate + split"] = t_load + t_clean + t_valid + t_split

    times["train"], model = timed(M.train, train_df, val_df)
    times["evaluate (test set)"], _ = timed(M.evaluate, model, test_df)
    times["feature importance"], _ = timed(M.global_feature_importance, model, test_df)

    person = test_df.iloc[0][FEATURES].to_dict()
    M.predict_with_explanation(model, person)  # warm-up
    calls = []
    for _ in range(20):
        t, _ = timed(M.predict_with_explanation, model, person)
        calls.append(t)
    times["predict (one click)"] = statistics.median(calls)

    times["rows after cleaning"] = float(len(cleaned))
    return times


STEP_ORDER = [
    "load", "clean", "validate", "split", "load + clean + validate + split",
    "train", "evaluate (test set)", "feature importance", "predict (one click)",
]


def render(results: Dict[int, Dict[str, float]]) -> str:
    sizes = sorted(results)
    lines = [
        "# Scaling results",
        "",
        f"Machine: {platform.platform()}, {os.cpu_count()} cores, Python {platform.python_version()}",
        f"pandas {pd.__version__}, numpy {np.__version__}",
        "",
        "Seconds per step (median of 20 for the prediction). Sizes above the real "
        f"dataset ({REAL_SIZE:,} rows) are resampled from it with noise on `bmi`.",
        "",
        "| Step | " + " | ".join(f"{n:,} rows" for n in sizes) + " | Growth, "
        f"{sizes[0]:,} to {sizes[-1]:,} rows |",
        "|---|" + "---|" * (len(sizes) + 1),
    ]
    for step in STEP_ORDER:
        vals = [results[n][step] for n in sizes]
        growth = vals[-1] / vals[0] if vals[0] > 0 else float("nan")
        lines.append(
            f"| {step} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {growth:.1f}x |"
        )
    lines.append("| rows after cleaning | " + " | ".join(
        f"{int(results[n]['rows after cleaning']):,}" for n in sizes) + " | |")

    if REAL_SIZE in results:
        lines += ["", f"## Performance budget at {REAL_SIZE:,} rows", "",
                  "| Step | Budget (s) | Measured (s) | Met? |", "|---|---|---|---|"]
        for step, budget in BUDGETS.items():
            got = results[REAL_SIZE][step]
            lines.append(f"| {step} | {budget:g} | {got:.3f} | {'yes' if got <= budget else 'NO'} |")
    return "\n".join(lines) + "\n"


def main(argv: List[str] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    base = clean_data(load_data(args.data))
    results = {}
    for n in args.sizes:
        print(f"Running {n:,} rows ...", flush=True)
        results[n] = run_size(base, n)
        print({k: round(v, 3) for k, v in results[n].items()}, flush=True)

    report = render(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print("\n" + report)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()

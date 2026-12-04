# Sleep, Lifestyle, and Daily Performance

[![CI](https://github.com/DarrenTheLamb01/dsc200-sleep-health/actions/workflows/ci.yml/badge.svg)](https://github.com/DarrenTheLamb01/dsc200-sleep-health/actions/workflows/ci.yml)

DSC 200 group project (UCSD, Fall 2026).

## Overview

We train a classification model to predict a person's risk of sleep disorder from lifestyle factors (stress, caffeine, work, physical activity, and others). An interactive Dash app lets a user enter their own information and see a predicted risk score, the factors driving it, and charts exploring how lifestyle relates to sleep disorder risk.

**Data:** [Sleep Health and Daily Performance Dataset](https://www.kaggle.com/datasets/mohankrishnathalla/sleep-health-and-daily-performance-dataset) (Kaggle, ~100,000 synthetic records, public domain).

**Disclaimer:** This is a class project built on synthetic data. It is not medical advice.

## Team

| Role | Owner | Owns |
|---|---|---|
| Data lead | Ethan Arnn | `src/data/` |
| Modeling lead | Ethan Hershman | `src/models/` |
| App / visualization lead | Tammy Nguyen | `src/app/` |
| Integration / spec lead | Darren Lam | repo, tests runner, spec |

Teammates: Ethan Arnn, Tammy Nguyen, Ethan Hershman.

## Setup

Requires Python 3.11 or newer (CI runs 3.11 and 3.14). All dependency versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/DarrenTheLamb01/dsc200-sleep-health
cd dsc200-sleep-health
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Get the data:** download the CSV from the Kaggle link above and save it as `data/sleep_health_dataset.csv`. The `data/` folder is gitignored, so do not commit the file.

**Train the model:** the app needs a trained model, which is also gitignored. Run `python -m src.models.train` once after installing (about 2 minutes). Retrain whenever you change the pinned scikit-learn version, because a saved model only loads under the version that made it.

## Run

```bash
python -m src.models.train    # train and save the model (first time only)
python -m src.app.app         # start the Dash app
pytest                        # run all tests
python -m src.benchmark       # measure how each step scales with data size
```

## Tests and CI

`pytest` runs the unit tests (`tests/unit`) and functional tests (`tests/functional`). Most use a small synthetic dataset and a tiny model trained on the fly, so they pass on a fresh clone with no CSV and no saved model. A few tests in `tests/functional/test_real_data.py` check the real CSV and the saved model (data loading, the quality targets in NFR-1, reproducibility in NFR-2); they skip themselves if `data/` or `models/` is empty.

**Data checks:** `validate_data` (in `src/data/pipeline.py`) runs after cleaning on every training run. It checks that all required columns are present, numeric columns are numeric, class labels are valid, no missing values are left, and values are in plausible ranges. `tests/unit/test_validation.py` feeds it deliberately bad data, and `test_train.py` checks that training stops on bad data. The data is a single CSV, so there are no joins to check.

GitHub Actions (`.github/workflows/ci.yml`) installs the pinned requirements and runs `pytest` on Python 3.11 and 3.14 for every push to `main` and every pull request. CI has no dataset, so the real-data tests are skipped there; run `pytest` locally with the CSV and a trained model to run all of them.

## Project layout

```
README.md
requirements.txt # pinned dependencies
.github/workflows/ci.yml   # runs the tests on every push and pull request
data/            # raw CSV goes here (gitignored)
src/
  data/          # loading, cleaning, validation, splitting
  models/        # training, evaluation, explanations
  app/           # Dash app, charts, input form
  benchmark.py   # scaling measurements
tests/
  unit/
  functional/
benchmarks/      # saved scaling results
models/          # saved model artifacts (gitignored)
```

## Interfaces between roles

Code against these signatures so the pieces fit together. If one needs to change, tell the team first.

| Module | Function | Returns |
|---|---|---|
| `src/data` | `load_data(path)` | DataFrame |
| `src/data` | `clean_data(df)` | DataFrame |
| `src/data` | `validate_data(df)` | the same DataFrame, or raises `ValueError` listing every problem |
| `src/data` | `split_data(df, target, seed)` | train, val, test DataFrames |
| `src/models` | `train(train_df, val_df)` | fitted model |
| `src/models` | `evaluate(model, df)` | dict of metrics |
| `src/models` | `predict_with_explanation(model, input_dict)` | `{risk_score, top_factors}` |
| `src/models` | `global_feature_importance(model, df)` | `{feature: importance}` |

## Model

**Classifier:** `HistGradientBoostingClassifier` with balanced class weights, predicting `sleep_disorder_risk` (Healthy / Mild / Moderate / Severe). Three hyperparameter settings are tried and the best by validation macro-F1 is kept.

**Baselines:** `python -m src.models.baselines` fits simpler models on the same features, preprocessing and 70/15/15 split, and scores them all on the test set:

| Model | Macro-F1 | Accuracy | Balanced accuracy | Severe recall |
|---|---|---|---|---|
| Most frequent class (always "Healthy") | 0.176 | 0.542 | 0.250 | 0.000 |
| Logistic regression | 0.723 | 0.800 | 0.762 | 0.807 |
| Random forest (300 trees) | 0.831 | 0.906 | 0.842 | 0.782 |
| **Gradient boosting (chosen)** | **0.867** | **0.942** | **0.881** | **0.831** |

The gap to logistic regression suggests the relationships are non-linear. Gradient boosting also beats the random forest on every metric. All models use balanced class weights except the most-frequent baseline.

**Features** (defined in `src/models/features.py`): only things a person can report about themselves, such as age, BMI, sleep duration, sleep latency, wake-ups, caffeine, alcohol, screen time, exercise, steps, naps, stress, work hours, resting heart rate, sleep aids, shift work, room temperature, weekend sleep difference, gender, occupation, chronotype, mental health condition and day type.

**Excluded columns:**

| Column | Reason |
|---|---|
| `sleep_quality_score`, `cognitive_performance_score`, `felt_rested` | Outcomes of sleep, not lifestyle inputs; they leak the target |
| `rem_percentage`, `deep_sleep_percentage` | Need a sleep tracker; users can't self-report them |
| `country`, `season` | No relationship with the target in this data |
| `person_id` | Identifier |

**Risk score:** expected severity across the four classes, scaled to [0, 1] (Healthy = 0, Mild = 1/3, Moderate = 2/3, Severe = 1). The model functions return this 0-1 value; the app shows it multiplied by 100 as a score out of 100, with one decimal (for example 0.352 is shown as 35.2). It is not the probability of having a disorder.

**Top factors:** for each feature, the change in risk score when that feature is reset to a typical training value (median, or most common category). The five largest by size are returned; positive means the feature raises this person's risk. The model functions give these changes on the 0-1 scale; the app multiplies them by 100 and labels them as points of the 0-100 score (for example +0.12 is shown as +12 points). Fields left out of `input_dict` are filled with typical values, so a partial form still works.

**Train and save:**

```bash
python -m src.models.train    # writes models/sleep_risk_model.joblib
```

The model file is gitignored, so each person runs this once locally. The app loads it with `load_model()`. The script loads, cleans, validates and splits the data with `src/data/pipeline.py`, so bad data stops training with a clear list of problems instead of failing later.

**Test set results** (15,000 held-out rows):

| Metric | Value |
|---|---|
| Macro-F1 | 0.867 |
| Accuracy | 0.943 |
| ROC AUC (one-vs-rest) | 0.991 |
| Recall: Healthy / Mild / Moderate / Severe | 0.996 / 0.907 / 0.791 / 0.831 |

## Scaling

`python -m src.benchmark` times each main step at 10,000, 100,000 (the real dataset) and 1,000,000 rows and saves the table to [`benchmarks/results.md`](benchmarks/results.md). Sizes above 100,000 rows are resampled from the real data with a little noise on `bmi`, so they extrapolate the real data rather than add real people. Results below are from one run on a 10-core Apple-silicon Mac (Python 3.14).

| Step | 100,000 rows | 1,000,000 rows | Growth for 10x the data |
|---|---|---|---|
| Load + clean + validate + split | 0.33 s | 3.3 s | 9.9x |
| Train (3 settings) | 43 s | 292 s | 6.9x |
| Evaluate on the test set | 0.87 s | 8.5 s | 9.8x |
| Feature importance (fixed 1,000-row sample) | 3.2 s | 4.6 s | 1.4x |
| One prediction (one click in the app) | 0.044 s | 0.090 s | 2.0x |

**Performance budget** (our own targets, checked at 100,000 rows): load + clean + validate + split within 10 s, training within 180 s, one prediction within 1 s. All three are met (0.33 s, 43 s, 0.044 s).

**How much to trust the numbers:** this is one run per size. An earlier run of the same script on the same machine gave 81 s for training at 100,000 rows (3.8x growth to 1,000,000 rows) and 0.13 s for one prediction, so training and prediction times can vary by a factor of two or three between runs. Read the table as orders of magnitude, not exact figures. The budget was met in both runs.

**What we take from it:**
- Training is the slowest step at every size and would stay the slowest with 10x more data (about 5 minutes at 1,000,000 rows in the latest run).
- Loading, cleaning, validating, splitting and evaluating grow roughly in line with the data (about 10x for 10x the data), and stay in the seconds range even at 1,000,000 rows.
- Feature importance is almost flat because it always uses a sample of at most 1,000 rows. One prediction stays far under a second at every size; each click scores 24 rows (the person plus one per feature reset to its typical value).
- Not measured: memory use, the time for the Dash callback itself, and repeated runs for a proper average.

## Workflow
- Commit small and often.
- Requirement IDs (FR-1, NFR-1) and test IDs (UT-1, FT-1) come from the project spec we submitted to the course.

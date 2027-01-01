# Machine Learning and Model Persistence

The model layer accepts Arrow feature tables, converts them internally to NumPy, and calls scikit-learn or XGBoost. Feature names, formulas, training time, and the underlying model can all be serialized.

## Supported models

| Type | API |
| --- | --- |
| Fixed linear weights | `ConstLinearModel` |
| Linear regression | `LinearRegression` |
| Lasso | `LassoRegression` |
| Logistic regression | `LogisticRegression` |
| Support-vector regression | `NvSVRModel` |
| Random forest | `RandomForestRegressor`, `RandomForestClassifier` |
| XGBoost | `XGBRegressor`, `XGBClassifier`, `XGBTrainer` |

At model construction, `features` may be a list of column names or a dictionary of expressions. Expressions are managed by `Transformer`, and actual model feature names are the sorted output names.

## Fixed-weight model

```python
import pyarrow as pa

from alphamind.model import ConstLinearModel

feature_table = pa.table({"momentum": [0.1, 0.3], "value": [0.2, 0.1]})
model = ConstLinearModel(
    features=["momentum", "value"],
    weights={"momentum": 0.6, "value": 0.4},
)
prediction = model.predict(feature_table)
```

The model looks up weights by feature name in `model.features` order.
Call `predict` directly. Calling `fit(x, y)` on `ConstLinearModel` raises
`NotImplementedError`.

## Training a linear regression

```python
import numpy as np
import pyarrow as pa
from alphamind.model import LinearRegression

x_train = pa.table({"momentum": [0.1, 0.3, 0.2], "value": [0.2, 0.1, 0.4]})
y_train = np.array([0.01, 0.02, 0.015])
model = LinearRegression(features=["momentum", "value"], fit_intercept=True)
model.fit(x_train, y_train)

predictions = model.predict(x_train)
score = model.score(x_train, y_train)
ic = model.ic(x_train, y_train)
```

`fit` selects only the columns corresponding to `model.features`, so the input Arrow table may also carry `trade_date`, `code`, and labels. `predict` returns a NumPy array; construct an Arrow table for external tabular results.

For single-output training and IC, provide targets of shape `(n,)` or
`(n, 1)`. IC calls the model's public prediction method. It returns `NaN`
for fewer than two pairs, nonfinite values or a constant vector.

Trainable models accept a keyword-only `sample_weight` vector with one finite,
nonnegative value per row and a positive total. Pass weights in input order.
`train_model` accepts weights and explicit validation with caller-supplied
`x_values` and `y_values`. Fixed-weight models cannot consume fit options.

## Walk-forward validation

Start with a daily Arrow panel of point-in-time features and one target per
security and date. The example trains a new linear model for each test date.
It leaves the last target unknown to demonstrate prediction before settlement.

```python
import datetime as dt
import pyarrow as pa
from alphamind.api import LinearRegression, run_walk_forward

days = [dt.date(2026, 1, day) for day in (5, 6, 7, 8, 9, 12, 13, 14)]
panel = pa.table(
    {
        "trade_date": [day for day in days for _ in range(3)],
        "code": ["A", "B", "C"] * 8,
        "signal": [-1.0, 0.0, 1.0] * 8,
        "label_start": [day for day in days[1:] + [None] for _ in range(3)],
        "label_end_date": [day for day in days[1:] + [None] for _ in range(3)],
        "dx": [-0.01, 0.002, 0.012] * 7 + [None] * 3,
    }
)
run = run_walk_forward(
    panel,
    LinearRegression(features=["signal"], fit_intercept=True),
    trial_id="linear-01",
    min_train_dates=4,
    data_version="toy-1",
)
assert run["folds"]["train_rows"].to_pylist() == [9, 12, 15, 18]
assert run["predictions"].num_rows == 12
assert run["metrics"]["coverage"][-1].as_py() == 0.0
```

`sample_index(panel)` checks unique, non-null `(trade_date, code)` keys,
preserves the code type and returns metadata sorted by these keys. Its
`row_index` is the zero-based position in the supplied table. Times use UTC
microseconds. Supply the actual publication times when available.

| Field | Meaning |
| --- | --- |
| `trade_date` | UTC midnight of the decision day |
| `decision_at` | Decision timestamp on that day, defaulting to `trade_date` |
| `feature_available_at` | Latest availability of the features and membership, defaulting to `trade_date`. Must be no later than the decision. |
| `label_start`, `label_end_date` | Inclusive return observations after the decision. The end column is required. An unknown end cannot enter forward training. |
| `label_available_at` | Publication time at or after the end. A supplied null excludes the row from forward training. |

`sample_index` checks each row independently. It cannot infer a rank's
availability from `available_at` or `cutoff_at`. Apply a
[shared cutoff](arrow-data.md#choose-the-cutoff-before-ranking) before
ranking, then set `feature_available_at` to cover all inputs and membership
used in that rank. A release one nanosecond before the cutoff can qualify
for the join. Passing a timestamp with a sub-microsecond remainder as a
sample time raises `pyarrow.ArrowInvalid`. Keep the original audit times
and avoid rounding publication times down.

`walk_forward_splits(panel, min_train_dates=4, train_dates=None, test_dates=1)`
reserves the first four observed dates before the first prediction. An expanding
window uses all prior dates. Set `train_dates` to a rolling window at least as
large as `min_train_dates`. Each consecutive test block shares a model trained
at its first decision. A shorter final block is retained. With explicit
publication times, a training label must be available strictly before the
earliest decision in the block. Otherwise its end must precede the first test
day. A window without eligible training labels raises `ValueError`.

`run_walk_forward` uses the same splits. The default target is `dx`.
Use `target="target"` for a separate model target and `sample_weight="weight"`
for a panel column. It drops nonfinite training targets and keeps all test
rows. Prepare causal features upstream. The runner does not fit a scaler or
verify the provenance of a supplied feature.

| Result | Contents |
| --- | --- |
| `trials` | Trial ID, model parameters, features, split settings, optional hypothesis and version strings, status and error category |
| `folds` | Model and fold IDs, training, validation and test dates, maturity exclusions, sample counts and native boosting rounds |
| `predictions` | Per-date, per-code predictions with target, supplied timing fields, IDs and raw `dx` when present |
| `metrics` | Daily Pearson IC, average-tie Rank IC, finite pair count, total rows, coverage and status |

Pass `output_dir` to write each table to a separate Parquet file under a new
directory named for `trial_id`. Use a fresh ID for each attempt. Existing
directories are never overwritten. After registration, a failed run records
the exception type, failing stage, test date for fit or prediction failures,
and completed folds, then re-raises. Supply `code_version`,
`data_version` and `hypothesis` to identify the research inputs. These records
contain evaluation results. Keep the source data and fitted models separately
when required for replay.

Use `daily_ic(predictions)` for a single trial with unique date and code
keys and columns `prediction` and `target`. Nonfinite pairs reduce coverage.
Correlations are null when the status is `insufficient` or `constant`.

For fold-local uniqueness weights, calibrated binary probabilities, CPCV paths,
paired comparisons and feature diagnostics, see
[Research validation and strategy comparisons](research-validation.md).

## Purged validation

`purged_kfold_splits(panel, n_splits=5, embargo=0)` groups consecutive
observed dates into folds. Each fold holds out all securities on its test
dates. It removes a training row if its closed return interval intersects any
test interval, including across securities. Gaps between test intervals stay
eligible. The embargo excludes the specified number of observed dates after
the latest test label end. This diagnostic can train on dates after the test
period. Use walk-forward evaluation for chronological deployment simulations.

Both splitters yield `TimeFold` objects. The indices refer to the original
input and select rows in ascending date and code order. Purging needs both
actual endpoints, for example from the [SQL range query](databases.md#forward-return-window-end-dates).

```python
from alphamind.api import purged_kfold_splits

complete = panel.slice(0, 21)
for fold in purged_kfold_splits(complete, n_splits=3, embargo=1):
    training = complete.take(fold.train)
    testing = complete.take(fold.test)
    assert training.num_rows and testing.num_rows
```

## Native XGBoost validation

```python
from alphamind.api import XGBTrainer

tree = XGBTrainer(
    features=["signal"],
    objective="reg:squarederror",
    n_estimators=15,
    early_stopping_rounds=2,
    eval_metric="rmse",
)
training, validation = panel.slice(0, 12), panel.slice(15, 6)
tree.fit(training, training["dx"].to_numpy(), eval_set=(validation, validation["dx"].to_numpy()))
importance = tree.feature_importance("gain")
```

An explicit `eval_set` is a single pair. Both tables must either carry
`trade_date` or omit it. Dated training observations and supplied label
end and publication times must precede the validation period. Pass a separate
`eval_sample_weight` for the explicit validation set.

Alternatively set `eval_sample` to the number of trailing dates or a fraction
of distinct dates rounded up. This mode keeps each date together and filters
immature training labels when timing columns are present. For undated input,
it warns and takes trailing rows in input order. Provide dates to guarantee
whole cross-sections. Early stopping requires one of these validation sources.

When `DataMeta` fetches a training window for an `XGBTrainer` with
`eval_sample`, it requests `fetch_train_phase(..., validation_size=...)`.
This splits before preprocessing and returns separate `train` and `validation`
parts with an aligned Arrow `index`. `train_model` returns the fitting subset
as its training arrays. Enable `label_cutoff="prior_session"` to check actual
end dates at both levels. The legacy SQL path only provides sample dates.

Native predictions and importances use the best iteration plus one when
early stopping is active. The trainer saves the validation boundaries,
objective and iteration limit. Older artifacts keep their full-tree prediction
behavior. `importances` returns split counts aligned with `model.features`,
including zeros. `feature_importance(method="weight")` returns `feature`,
`method` and `value` in that same order. Native `score` uses R² for
`reg:*` objectives and accuracy for binary or multiclass classification.

## Using Composer

`train_model` and `predict_by_model` process Arrow data directly:

```python
from alphamind.model.composer import Composer, predict_by_model, train_model

x_test = pa.table({"code": ["A", "B"], "momentum": [0.4, 0.2], "value": [0.2, 0.3]})
y_test = np.array([0.025, 0.016])
template = LinearRegression(features=["momentum", "value"], fit_intercept=True)
model, x_used, y_used = train_model(
    "2026-01-16",
    template,
    x_values=x_train,
    y_values=y_train,
)
predictions, features = predict_by_model(
    "2026-01-16",
    model,
    x_values=x_test,
    codes=x_test["code"],
)
```

`predictions` is an Arrow table containing `code` and `prediction`.

`Composer` additionally stores multiple models by date:

```python
composer = Composer(alpha_model=template, data_meta=None)
composer.train("2026-01-15", x=x_train, y=y_train)
predictions, features = composer.predict("2026-01-16", x=x_test)
score, x_used, y_used = composer.score("2026-01-16", x=x_test, y=y_test)
ic, x_used, y_used = composer.ic("2026-01-16", x=x_test, y=y_test)
```

Train at least one model dated strictly before the evaluation date. Check that this condition holds for every date in a historical evaluation. With explicit features, `Composer.predict` uses the input `code` column if present and otherwise uses zero-based row numbers.

Supply a `DataMeta` instance for SQL-backed calls that fetch their own inputs. Its parameters include rebalancing frequency, universe, number of training batches, risk-neutralization columns, risk model, preprocessing, warm-up window, and data-source URI.

## Data-preparation interfaces

- `fetch_data_package`: construct multiple training/prediction time buckets in one operation.
- `fetch_train_phase`: construct the training window before a specified reference date.
- `fetch_predict_phase`: construct the prediction cross-section for a reference date, optionally filling factors with trading-day medians.
- `prepare_data`: read and join factors, labels, industries, and benchmarks.
- `batch_processing`: split numerical windows into training and prediction buckets.

These interfaces use the database data model. For local files, you can
filter dates in Arrow and pass tables to `fit` or `train_model`. The
[Parquet demo](../examples/parquet_demo/README.md#workflow-and-code-entry-points)
adds `label_end_date` to the processed panel and calls
[`run_walk_forward`](#walk-forward-validation) to predict the final date.

### Prediction at the reference date

`fetch_predict_phase` accepts a SQL engine, factor expressions or a
`Transformer`, a reference date, a rebalancing frequency, and a universe.
Use `warm_start` to fetch earlier observations for window expressions. With
`fillna=True`, Arrow `null` factor values are filled using each trading
day's factor medians. After this step, assets with any required feature
still set to `null` or `NaN` are excluded from the prediction cross-section.
When `neutralized_risk` is set, the engine fetches those exposures separately
and drops rows with missing requested exposures. A factor named `BETA` can
still be neutralized against the risk model's `BETA` column. The feature
keeps its name and the exposure comes from the matching `(trade_date, code)`
risk row. Forward labels use the same keys and may be missing.

Risk queries receive distinct factor dates in ascending order. The reference
date comparison respects the Arrow timestamp unit (seconds through nanoseconds)
and compares instants across time zones.

When the reference date is the latest eligible date, preprocessing uses
up to the last `batch` available dates ending on that date. The result keeps
only the reference-date rows. Its `predict` dictionary contains an Arrow
feature table `x` and one-dimensional NumPy arrays `code` and `y`, in
matching row order. Use `code` to align assets. The result also includes
`x_names` in feature-column order. If there are no eligible rows or the
latest eligible date differs from the reference date, the table and arrays
are empty.

### Prediction rows with missing labels

`prepare_data` returns labeled rows by default. With
`include_unlabeled=True`, missing future returns leave a null `dx` alongside
the corresponding feature row. `fetch_data_package` uses this mode. For each
prediction date it retains eligible codes and features even if the entire
date lacks returns. Its numerical prediction targets use `NaN` for unavailable
labels. The Arrow settlement table retains the source values and nulls.

Batch training excludes nonfinite labels before preprocessing and raises
`ValueError` for a window with no eligible labels. Both this path and the
default `fetch_train_phase` align the features, labels, codes and required
risk records on unique `(trade_date, code)` keys in ascending order. A missing
required risk record removes the whole sample even when neutralization is off.
Filtering missing labels alone does not check when a return became observable.

### Training with completed return labels

Set `label_cutoff="prior_session"` on `DataMeta` to use completed labels when
`train_model`, `Composer`, or `Strategy` fetches training data. Direct callers
can pass the same keyword to `fetch_train_phase`.

```python
from alphamind.data.engines.universe import Universe
from alphamind.model.composer import DataMeta

training = DataMeta(
    freq="5b",
    universe=Universe("hs300"),
    batch=4,
    warm_start=2,
    label_cutoff="prior_session",
)
assert DataMeta.load(training.save()).label_cutoff == "prior_session"
```

Set `data_source` to the SQL URI before using this configuration to fetch data.
Use the built-in absolute forward log return as the label (`fit_target=None`).
The [SQL return query](databases.md#forward-return-window-end-dates) identifies
`label_end_date` from the last actual market observation used for each security's
label. Fetched training labels use the return horizon associated with `freq`
and an offset of zero. The cutoff keeps finite labels whose end date is strictly
before the decision date `ref_date`. Labels ending on that date are excluded.
Callers supply point-in-time features and exposures.

`batch` must be a positive integer. The window contains the last `batch`
scheduled sample dates strictly before `ref_date` on the SSE calendar, based on
the configured frequency. Dates with no eligible rows still occupy a slot.
`warm_start` supplies earlier history for factor expressions.

Within the sample window, factors, labels, and exposures must each have unique,
non-null `(trade_date, code)` keys. They can arrive in different row orders.
Training aligns the tables, filters labels and unusable feature or exposure
rows, then runs preprocessing and neutralization. The training log counts
missing or invalid labels separately from labels that have yet to mature.
The result has `x_names` and a `train` dictionary with `x` (an Arrow feature
table), `y` (a NumPy array of shape `(n, 1)`), and `code` (a one-dimensional
NumPy array). All three share ascending `(trade_date, code)` row order.

An unsupported engine, a missing end-date column, an end date on or before its
sample date, invalid keys, a custom fit target, or an empty eligible window
raises `ValueError`. The cutoff applies to fetched training inputs. Explicit
training arrays, fixed-weight models, prediction, and `fetch_data_package`
follow their own data paths.

#### Configuration compatibility

`label_cutoff=None` uses the historical training path. An absent or JSON
`null` key loads as `None`, and `DataMeta.save()` omits the key at that default.
An enabled cutoff is stored under `data_meta` when saving a `Composer`.
Upgrade readers before sharing enabled configurations, since older readers
ignore the cutoff and train using the historical path. The current serializer
saves `post_process` independently of `pre_process`. A postprocessor omitted
from an older saved configuration must be supplied again.

## Saving and loading

```python
from alphamind.model import load_model

description = model.save()
restored = load_model(description)
restored_predictions = restored.predict(x_test)
```

The description contains:

- Model class path, language, and save time.
- Feature names, factor formulas, and fit targets.
- Serialized underlying-model content and training time.
- scikit-learn or XGBoost versions.
- Linear-model weights, where applicable.

A warning is logged when the current environment's library version is older than the version used to save the model. Serialization uses Python object encoding; load model descriptions only from trusted sources.

## Training guidelines

- Align training labels and features by key and order.
- Keep future data out of preprocessing, risk neutralization, and training windows.
- Classification labels should be categories; regression labels should be one-dimensional numerical arrays.
- Attach `trade_date` and `code` when saving predictions.
- Evaluate models with IC, quantile returns, and portfolio results together rather than relying only on fit scores.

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

Weight dictionaries map keys to features and do not depend on dictionary declaration order. Fixed models do not require `fit`.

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

These interfaces depend on the database data model. Pure Parquet workflows can filter dates directly with Arrow and pass tables to `fit` or `train_model`, as demonstrated by the demo.

### Prediction at the reference date

`fetch_predict_phase` accepts a SQL engine, factor expressions or a
`Transformer`, a reference date, a rebalancing frequency, and a universe.
Use `warm_start` to fetch earlier observations for window expressions. With
`fillna=True`, Arrow `null` factor values are filled using each trading
day's factor medians. After this step, assets with any required feature
still set to `null` or `NaN` are excluded from the prediction cross-section.
Assets with missing requested risk exposures are also excluded. Forward
labels are joined by `(trade_date, code)` and may be missing.

When the reference date is the latest eligible date, preprocessing uses
up to the last `batch` available dates ending on that date. The result keeps
only the reference-date rows. Its `predict` dictionary contains an Arrow
feature table `x` and one-dimensional NumPy arrays `code` and `y`, in
matching row order. Use `code` to align assets. The result also includes
`x_names` in feature-column order. If there are no eligible rows or the
latest eligible date differs from the reference date, the table and arrays
are empty.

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

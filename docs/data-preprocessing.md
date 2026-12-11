# Data Preprocessing

Preprocessing functions operate on NumPy numerical matrices. Arrow tables enter this layer through `to_numpy` and are converted back to Arrow tables afterward. Cross-sectional research should normally process each `trade_date` independently to avoid mixing data from different dates.

## Standard workflow

Start with an Arrow table `section` for one trading date. Keep factor, risk, and optional group-label rows in the same asset order.

```python
import numpy as np
import pyarrow as pa

from alphamind.data.arrow import to_numpy, with_column
from alphamind.data.processing import factor_processing
from alphamind.data.standardize import standardize
from alphamind.data.winsorize import winsorize_normal

section = pa.table(
    {
        "momentum": [0.1, 0.4, 0.2, 0.3, 0.0, -0.2],
        "value": [0.3, 0.1, -0.1, 0.0, 0.2, 0.4],
        "SIZE": [0.2, 0.4, 0.3, -0.1, -0.2, 0.1],
    }
)
values = to_numpy(section, ["momentum", "value"], dtype=float)
risk = to_numpy(section, ["SIZE"], dtype=float)
processed = factor_processing(
    values,
    pre_process=[winsorize_normal, standardize],
    risk_factors=risk,
    post_process=[standardize],
)
for index, name in enumerate(["momentum", "value"]):
    section = with_column(section, name, processed[:, index])
```

The processing order is fixed:

1. Run each `pre_process` step in order.
2. When `risk_factors` is provided, drop columns whose sum across the supplied rows is exactly zero, then neutralize by regression. Centered risk columns can also meet that condition. To use them in the regression, call `neutralize` directly.
3. Run each `post_process` step in order.

`groups` is passed to every processor and to the neutralization function for finer-grained processing. Use one integer group ID per row if neutralizing by group.

## Winsorization

```python
from alphamind.data.winsorize import NormalWinsorizer, winsorize_normal

clipped = winsorize_normal(values, num_stds=3, ddof=1, method="flat")
train_values, test_values = values[:4], values[4:]
processor = NormalWinsorizer(num_stds=3, method="flat")
processor.fit(train_values)
clipped_test = processor.transform(test_values)
```

- `method="flat"` clips values at the mean plus or minus `num_stds` standard
  deviations. `method="interp"` ranks the outliers within each tail and places
  them in a band extending `interval` standard deviations beyond that bound.
- Both methods return a NumPy array with the same shape and row order as the
  two-dimensional input. For grouped processing, supply one label per row.
  Rows from the same group can be interleaved.
- `winsorize_normal` calculates statistics on its input sample.
  `NormalWinsorizer.transform` uses statistics from `fit`. Use the same
  columns in the same order and, for a grouped fit, supply labels seen
  during fitting. Unseen labels raise `ValueError`. Interpolation ranks the
  outliers in the transform sample.

## Standardization

```python
from alphamind.data.standardize import Standardizer, projection, standardize

zscore = standardize(values, ddof=1)
standardizer = Standardizer(ddof=1)
standardizer.fit(train_values)
new_zscore = standardizer.transform(test_values)
unit_projection = projection(values, axis=1)
```

The standard-deviation floor is `1e-8` to prevent division by zero for constant columns. For grouped processing, stateful transforms require every new data label to have appeared during `fit`.

## Neutralization

```python
from alphamind.data.neutralize import neutralize

industry = np.array([0, 1, 0, 1, 2, 2])
residual = neutralize(risk, values)
residual_by_industry = neutralize(risk, values, groups=industry)
residual, detail = neutralize(risk, values, detail=True)
```

`risk` has shape `(n_samples, n_risks)`. Supply `values` as a vector or a matrix and `groups`, if used, as one integer group ID per row. The residuals have shape `(n_samples, n_values)`, including a single column for a vector input. With `detail=True`, the function returns `(residuals, detail)`. Both entries in `detail` have shape `(n_samples, n_risks, n_values)`:

- `exposure`: regression coefficients, repeated for each row in the regression's group.
- `explained`: the return or factor component explained by the risk factors.

A pseudoinverse fallback is used when the primary solve fails. Neutralization does not mean deleting risk data; portfolio construction may still require the original exposure matrix.

## Ranks and quantiles

```python
from alphamind.data.quantile import quantile
from alphamind.data.rank import percentile, rank

signal = values[:, 0]
zero_based_rank = rank(signal)
percentiles = percentile(signal)
bins = quantile(signal, n_bins=5)
```

Use a one-dimensional signal with one value per asset. `rank` and `percentile` return column arrays. Ranks start at zero, percentiles lie in `[0, 1]`, and `quantile` returns a one-dimensional array of zero-based bucket numbers. See [Factor expressions](factor-expressions.md#cross-sectional-groups) for cross-sectional calculations on Arrow panels.

## Avoiding data leakage

- Winsorize and standardize each cross-section independently.
- Use only risk exposures and factor values known at the time.
- Separate training and prediction windows, and never use future returns.
- Do not treat nulls from incomplete windows as zero during training.
- Use identical feature ordering and processing pipelines for training and prediction.

See [`process_features` in the Parquet demo](../examples/parquet_demo/demo.py) for complete cross-section-by-cross-section processing.

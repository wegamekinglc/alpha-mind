# Arrow and Files

## Data boundaries

`alphamind.data.arrow` is the boundary between files, databases, and internal numerical calculations. Reads return a `pyarrow.Table`. Writes accept tables, record batches, record-batch readers, and objects with a `to_pyarrow()` method. A write returns the destination `pathlib.Path`.

```python
import pyarrow as pa
from alphamind.data import read_table, write_table

source = pa.table({"code": ["000001", "000002"], "value": [1.0, 2.0]})
write_table(source, "factor.parquet")
loaded = read_table("factor.parquet")
assert isinstance(loaded, pa.Table)
```

Do not use `.to_pandas()` to exchange data between modules. Convert explicitly at a numerical function boundary when matrix operations are required:

```python
from alphamind.data.arrow import column_values, to_numpy

matrix = to_numpy(loaded, ["value"], dtype=float)  # shape: (n, 1)
vector = column_values(loaded, "value")  # shape: (n,)
```

## Supported formats

| Format | Extensions | Read | Write | Notes |
| --- | --- | --- | --- | --- |
| Parquet | `.parquet`, `.pq` | `read_parquet` / `read_table` | `write_parquet` / `write_table` | Zstandard compression by default |
| Arrow IPC | `.arrow`, `.ipc` | `read_table` | `write_table` | Reads IPC files or streams and writes Feather V2 IPC files by default |
| Feather | `.feather` | `read_table` | `write_table` | Arrow Feather files |
| CSV | `.csv` | `read_table` | `write_table` | Accepts PyArrow CSV options |

When the extension is insufficient, pass `file_format="parquet"` explicitly. An unrecognized format raises `ValueError`.

## Parquet column pruning and filtering

```python
from alphamind.data import read_parquet, write_parquet

write_parquet(source, "factor.parquet", compression="zstd", compression_level=5)
selected = read_parquet(
    "factor.parquet",
    columns=["code", "value"],
    filters=[("code", "in", ["000001", "000002"])],
)
```

`columns` reduces the number of columns read. `filters` uses PyArrow filter expressions and can be pushed down into the read. Other keyword arguments are passed to `pyarrow.parquet.read_table` or `write_table`.

IPC and Feather do not support these `columns` / `filters` arguments. CSV supports column selection only after reading and does not support `filters`.

## Type normalization

`as_arrow` and file reads normalize common external types:

- All Arrow date columns are converted to `timestamp[us, UTC]`.
- For names ending in `date` or equal to `updatetime` (case-insensitive), string and null columns are cast to timestamps. Naive timestamps are assigned UTC and keep their original precision. Timezone-aware timestamps are converted to `timestamp[us, UTC]`.
- Binary, large binary, and large string are converted to string.
- Decimal is converted to float64.

Consequently, temporal column types may differ before and after a write/read round trip. Security identifiers should be explicit strings to avoid losing leading zeros; float64 is recommended for risk variances, returns, and weights.

## Point-in-time feature alignment

Call `alphamind.data.join_point_in_time` before evaluating
[factor expressions](factor-expressions.md) or [preprocessing a cross-section](data-preprocessing.md).
Keep each historical release and the time it first became available to the
strategy. A snapshot containing only the latest revision cannot reconstruct
what the strategy knew at an earlier decision.

### Inputs and keys

| Input | Unique key | Other required columns |
| --- | --- | --- |
| `decisions` | `(trade_date, code)` | `decision_at` for that security and day, plus any grouping columns |
| `versions` | `(code, observation_date, available_at)` | All requested features, with one complete version per row |

Both inputs accept a PyArrow table, record batch, batch reader, or an object
whose `to_pyarrow()` returns one of these. The join consumes each reader once.
Neither input needs sorting. Keys and event times must be non-null.

- Use nonempty Arrow `string` or `large_string` values for `code`. Matching is
  exact, including case, spaces and leading zeros.
- Supply `trade_date` and `observation_date` as `date32` or timestamps at exactly
  midnight UTC. Naive date labels count as UTC.
- Supply `decision_at` and `available_at` as timezone-aware timestamps that fit
  in UTC nanoseconds.
- Pass `feature_columns` by keyword as a nonempty sequence of distinct, nonempty
  column names, such as `["raw_value", "sector"]`. A bare string or a version
  key column is invalid.

The join checks all rows, including unmatched ones. Two decisions for the
same code and date conflict even if their cutoffs differ. Invalid options,
missing or ambiguous required columns, null or duplicate keys, invalid dates
or event times and output name collisions raise `ValueError`. Unsupported
input objects raise `TypeError`.

### Choose the cutoff before ranking

By default (`cutoff_by=None`), each row uses its own `decision_at`. This
works for independent signals. In a cross-sectional rank, a revision
available to B at 15:00 could also change A's 09:30 rank. Give the join
the full set of decisions that feed the calculation.

| Calculation | Keyword | Cutoff for every member |
| --- | --- | --- |
| Market-wide rank | `cutoff_by=["trade_date"]` | Earliest decision that day |
| Rank within each sector | `cutoff_by=["trade_date", "sector"]` | Earliest decision in that sector that day |

The join takes the minimum **before** looking for versions. Even a security
with no release can set the cutoff. Membership and grouping values must
already be known then. Supply distinct, nonempty column names from
`decisions`, including `trade_date`, as a sequence. Bare strings, nested
keys, nulls, NaNs and empty string values are invalid. Dictionary keys
group by decoded value. Grouping affects version selection only. Specify
the [rank groups](factor-expressions.md#cross-sectional-groups) separately.

### Which version wins

For the same code, keep versions with `observation_date <= trade_date` and
`available_at <= cutoff`. The join compares instants in UTC nanoseconds.
A release at the cutoff qualifies. A release one nanosecond later does not.
Choose the latest eligible observation date, then the latest available revision
of **that observation**. A late correction to an older observation cannot
displace a newer visible one.

The optional keyword `max_age_days` limits `trade_date - observation_date` in
**calendar days**, including the boundary. The default `None` imposes no age
limit. Use a nonnegative integer, excluding booleans. Zero requires a same-day
observation. For example, a December 7 observation first released on December 9
qualifies at release with `max_age_days=2` and expires on December 10.

### Result and missing values

The returned `pyarrow.Table` preserves every decision row in input order,
including the original columns, types and metadata. It appends nullable
features in request order with their source types, then `observation_date`
(`date32`) and `available_at` (`timestamp[ns, tz=UTC]`). Grouped joins also
append `cutoff_at` (`timestamp[ns, tz=UTC]`) last, leaving `decision_at`
intact. Only grouped joins reserve the name `cutoff_at`. The default keeps
an existing column of that name and adds no cutoff column.

- **No match** leaves the features and both source fields null. A grouped
  row still records its cutoff.
- **A matched version** supplies both source fields even if a feature is null or NaN.
  All features come from that row. The join never fills gaps from older versions.

Typed empty inputs are valid. Empty decisions produce the full output schema
with zero rows. Empty versions leave every decision unmatched.

Keep the joined table for auditing and pass only the keys and columns needed
by `Transformer`. The project's pinned calc-flow version rejects
`timestamp[ns, tz=UTC]` in the input schema, even for an unused column.
See the [Parquet demo's release history example](../examples/parquet_demo/README.md#align-releases-before-ranking)
for a runnable join followed by a cross-sectional rank.

For [daily sample validation](machine-learning.md#walk-forward-validation),
provide the derived feature's actual `feature_available_at`. A row's release
time alone cannot establish when the whole rank was available. The join
keeps nanoseconds, while `sample_index` requires times representable exactly
in UTC microseconds.

## Common Arrow helpers

```python
from alphamind.data.arrow import (
    align_values,
    as_arrow,
    drop_duplicates,
    drop_nulls,
    from_numpy,
    replace_inf,
    with_column,
)

clean = replace_inf(loaded)
clean = drop_nulls(clean, ["code", "value"])
clean = drop_duplicates(clean, ["code"])
clean = with_column(clean, "value", [2.0, 3.0])
new_table = from_numpy([[1.0, 2.0], [3.0, 4.0]], names=["f1", "f2"])
weights = align_values(["000002", "000003"], clean["code"], clean["value"], default=0.0)
assert weights.to_pylist() == [3.0, 0.0]
```

- `drop_nulls` also removes floating-point NaN values by default.
- `drop_duplicates` keeps the first row for each key in input order. An empty key list returns an empty table with the input schema.
- `from_numpy` accepts one- or two-dimensional arrays; a one-dimensional array becomes a single column.
- `with_column` replaces an identically named column or appends one when absent.
- `align_values` preserves target code order and returns an Arrow array. The last value is used for duplicate source codes. Missing target codes and matched null values receive `default`.

## Data-quality recommendations

Before calculating windowed factors or joining risk data:

1. Fix the schemas of `trade_date`, `code`, and risk columns.
2. Sort by `trade_date` and `code`, then check key uniqueness.
3. Distinguish `null`, NaN, and infinity; do not fill missing windows with zero by default.
4. Ensure asset ordering within each cross-section matches the NumPy risk matrices.
5. Save each research stage's inputs and outputs as Parquet for auditability and reproducibility.

See the [Parquet demo](setup.md) for a complete file workflow.

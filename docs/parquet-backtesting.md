# Ranked Backtesting with Parquet

Use `run_rank_backtest` for an equal-weight portfolio built from scores that
are already known at each decision. The Python function consumes Arrow inputs
without a database.

```python
from alphamind.strategy import run_rank_backtest

returns, positions = run_rank_backtest(panel, schedule, top_n=2)
```

Both inputs accept an Arrow table, record batch, batch reader, or
`to_pyarrow()` provider.

| Input | Required columns | Contract |
| --- | --- | --- |
| Panel | `trade_date`, `code`, `score`, `dx` | One row per decision and security. The key `(trade_date, code)` must be unique and non-null. Use nonempty Arrow UTF-8 strings for codes to preserve leading zeros. `score` and `dx` are numeric and converted to `float64`. |
| Schedule | `trade_date`, `period_end` | One row per decision with non-null dates and unique `trade_date`. Each end follows its decision and equals the next decision date if there is one. Supply the final end date explicitly. |

Date fields accept Arrow dates, timestamps, or `YYYY-MM-DD` strings. Naive
timestamps are interpreted as UTC. All values must represent midnight UTC.
The function accepts unsorted inputs and additional columns. The supplied
schedule defines the holding periods. Extra panel dates are ignored for ranking
and settlement, and their keys are still validated.

For each scheduled date, select exactly `top_n` securities by descending
finite `score`, breaking ties by ascending `code`. Each receives weight
`1 / top_n`. `top_n` must be a positive integer and booleans are rejected.
An empty or invalid schedule, invalid keys or columns, a missing panel date,
too few finite scores, or a selected security with missing or non-finite
`dx` raises `ValueError`. An unsupported Python input object raises
`TypeError`. Missing scores are skipped. Returns for securities outside the
selection do not affect settlement.

Supply each selected security's forward **log return** `dx` from `trade_date`
through that period's `period_end`. Portfolio settlement converts the
individual returns to simple returns, weights them, and converts back to a
log return using `log1p(sum(weight * expm1(dx)))`. For example, gains of
20% and losses of 10% with equal weights give `log(1.05)`. The implementation
uses the equivalent stable log-mean-exp calculation. Holdings execute at
their target weights with no costs. Turnover is the sum of absolute weight
changes over the union of the old and new securities, using zero weight for
an absent holding. The first portfolio starts from cash and has turnover 1.

| Arrow result | Columns | Ordering |
| --- | --- | --- |
| `returns` | `trade_date`, `period_end`, `return`, `turn_over` | One row per decision, ascending by `trade_date` |
| `positions` | `trade_date`, `code`, `weight` | Selected holdings, ascending by `(trade_date, code)` |

Both date columns use `timestamp[us, tz=UTC]`, `code` is `string`, and
return, turnover, and weight columns are `float64`. `trade_date` marks the
decision in both tables. `period_end` marks when that period's return is
realized.

## CLI and output publication

```bash
uv run alphamind backtest-parquet --panel panel.parquet \
    --schedule schedule.parquet --top-n 2 --output rank-results
```

The CLI reads the same input schema and publishes `returns.parquet` and
`positions.parquet` together in a new directory. The target path must be
absent, even if an existing directory is empty. The command stages both files
in the output parent directory, then publishes them with the Linux
`renameat2(RENAME_NOREPLACE)` operation. The C library, kernel, and target
filesystem must support that operation. Publication fails on macOS, Windows,
and Linux environments without that support. The Python API can compute both
tables on any platform where Alpha-Mind runs. You can save them with Arrow I/O
using your application's publication requirements.

Successful publication exits with status 0. CLI usage errors exit with status
2. Input, backtest, or publication errors exit with status 1 and a message on
stderr. An ordinary failure cleans up staged files, preserves any existing
destination, and leaves no partial result at the target path.

See the [two-period example](../examples/parquet_demo/README.md#backtest-your-own-ranked-panel)
for a panel and schedule you can run through both entry points.

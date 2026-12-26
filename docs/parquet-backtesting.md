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
through that period's `period_end`. The gross portfolio log return is
`log1p(sum(weight * expm1(dx)))`. For example, gains of 20% and losses of 10%
with equal weights give `log(1.05)`. The implementation uses the equivalent
stable log-mean-exp calculation.

## Target turnover and transaction costs

The portfolio starts in cash. Turnover is the sum of absolute changes in
target weights over the union of the previous and new holdings. An absent
security has weight zero. The initial purchase has turnover 1. Switching
entirely from A to B has turnover 2 because both the sale and purchase count.
This calculation ignores price drift between decisions. The final
`period_end` settles the last return without an extra liquidation.

The ranking function and CLI always compare targets. For a separate
[drifted turnover report](research-validation.md#turnover-after-market-moves),
pass the selected `positions` and original security returns to `portfolio_report`.
Use `schedule=returns.select(["trade_date", "period_end"])` to reuse the
typed dates. The report rejects plain `YYYY-MM-DD` strings in `period_end`.
See the [fee example](../examples/parquet_demo/README.md#compare-gross-and-net-ranked-returns).

Pass `transaction_cost_bps` by keyword to charge basis points per unit of
turnover. Use a finite, nonnegative number representable as a float.
Invalid rates, including booleans and Python strings, raise `ValueError`.

| Rate | Meaning of `return` | Extra columns in `returns` |
| --- | --- | --- |
| Omitted or `None` | Gross log return | None |
| Explicit `0` | Equal to the gross log return | `gross_return`, `transaction_cost` (zero) |
| Positive | Net log return | `gross_return`, `transaction_cost` |

The fee is a fraction of the period's starting NAV. Deduct it from the
gross growth factor before taking the logarithm.

```text
transaction_cost = turn_over * (transaction_cost_bps / 10_000)
return = log(exp(gross_return) - transaction_cost)
```

The implementation evaluates this formula in the log domain and preserves
the gross return exactly when the cost is zero. A negative net log return
is valid. A zero or negative growth factor after fees raises `ValueError`
with the decision's `trade_date`.

## Arrow outputs

The function returns `(returns, positions)`. Fees leave the selected
securities, weights and turnover unchanged.

| Arrow result | Columns | Ordering |
| --- | --- | --- |
| `returns` | `trade_date`, `period_end`, `return`, `turn_over`, followed by `gross_return`, `transaction_cost` when a rate is supplied | One row per decision, ascending by `trade_date` |
| `positions` | `trade_date`, `code`, `weight` | Selected holdings, ascending by `(trade_date, code)` |

Both date columns use `timestamp[us, tz=UTC]`, `code` is `string`, and
all numerical columns are `float64`. `trade_date` marks the
decision in both tables. `period_end` marks when that period's return is
realized.

## CLI and output publication

Use `--transaction-cost-bps 10` for ten basis points per unit of turnover.
Omit the option for four return columns or pass `0` for six columns with
zero fees.

```bash
uv run alphamind backtest-parquet --panel panel.parquet \
    --schedule schedule.parquet --top-n 2 --transaction-cost-bps 10 --output rank-results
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

Successful publication exits with status 0. A missing option value or a
value that cannot be parsed as a float is a usage error (exit 2). Input,
backtest and publication errors exit with status 1. For a parsed negative
or nonfinite rate, stderr identifies `transaction_cost_bps`. For a nonpositive
net growth factor, it identifies the decision date. Both diagnostics start
with `backtest-parquet: run rank backtest:`. An ordinary failure cleans up
staged files, preserves any existing destination and leaves no partial result.

The Parquet demo includes a [two-period ranking example](../examples/parquet_demo/README.md#backtest-your-own-ranked-panel)
and a [fee example](../examples/parquet_demo/README.md#compare-gross-and-net-ranked-returns)
that compares both output files with the Python results.

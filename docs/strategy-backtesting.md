# Strategy Backtesting

The database-backed `Strategy` connects data loading, period-by-period model
training, portfolio construction, and execution. If you have Parquet files of
scores and forward returns, start with [Ranked backtesting with Parquet](parquet-backtesting.md).

Use `run_intraday_backtest` to replay timestamped bars and target weights from
Arrow or Parquet, or `run_sql_intraday_backtest` to replay data stored in MySQL,
PostgreSQL, or ClickHouse. See [Intraday bar backtesting](#intraday-bar-backtesting).

## Database strategy

Set `ALPHAMIND_MYSQL_URI` to a populated MySQL research database. Before
starting Python, select the backend and make the `EMA5D` column available
to the engines created by both `Strategy` and `DataMeta`.

```bash
export DB_VENDOR=mysql
export FACTOR_TABLES=factor_momentum
```

The [factor table](databases.md#factor-and-market-data-queries) must cover
the training history before the first decision. Include market observations
beyond the last decision to settle its forward returns.

```python
import os

from alphamind.data.engines.universe import Universe
from alphamind.formula import LAST
from alphamind.model import LinearRegression
from alphamind.model.composer import DataMeta
from alphamind.portfolio.constraints import BoundaryType, create_box_bounds
from alphamind.strategy.strategy import RunningSetting, Strategy

universe = Universe("hs300")
alpha_model = LinearRegression(
    features={"momentum": LAST("EMA5D")},
    fit_intercept=True,
)
data_meta = DataMeta(
    freq="5b",
    universe=universe,
    batch=4,
    neutralized_risk=["SIZE"],
    risk_model="short",
    pre_process=["winsorize_normal", "standardize"],
    post_process=["standardize"],
    warm_start=4,
    data_source=os.environ["ALPHAMIND_MYSQL_URI"],
    label_cutoff="prior_session",
)
strategy = Strategy(
    alpha_model,
    data_meta,
    universe,
    start_date="2025-01-01",
    end_date="2025-12-31",
    freq="5b",
    benchmark=300,
    industry_cat="sw",
    industry_level=1,
)
bounds = create_box_bounds(
    ["total", "SIZE"],
    BoundaryType.ABSOLUTE,
    l_val=[0.0, -0.05],
    u_val=[0.0, 0.05],
)
setting = RunningSetting(
    lbound=0.0,
    ubound=0.02,
    bounds=bounds,
    rebalance_method="risk_neutral",
    turn_over_target=0.2,
    on_infeasible="raise",
)
returns, positions, diagnostics = strategy.run(setting, return_diagnostics=True)
```

The example pairs the `hs300` universe with benchmark `300`. The `total`
constraint fixes the portfolio's weight sum to the benchmark weight present
among the candidates. Check that these weights sum to one on each decision
date for a fully invested portfolio. At a 2% cap this requires at least 50
eligible securities.

`Strategy` and `DataMeta` use the shared `SqlEngine` import. PostgreSQL is the default and `DB_VENDOR=mysql` selects MySQL. Use a matching data-source URI, industry category, and benchmark identifier for the selected backend. See [Databases](databases.md#selecting-a-backend).

## Data preparation

`prepare_backtest_data` reads and joins:

- Factor-expression results.
- Industry matrices.
- Benchmark weights.
- The factor risk model and risk exposures.
- Forward logarithmic returns for securities and indices.

Join keys are `trade_date` and `code`. Missing benchmark weights are filled with zero, and an all-one `total` exposure column and a `benchmark` indicator column are generated. Results are stored in `strategy.total_data`, sorted by date and code.

Factors, industry membership and risk exposures determine the candidate rows.
Forward returns are left-joined for settlement. A missing return leaves
the candidate eligible, even when every return for that date is missing.
The strategy excludes `dx` and `label_end_date` from the inputs to prediction
and portfolio construction.

`prepare_backtest_models` calls `train_model` on each rebalancing date and
obtains the training window through `DataMeta`. Use the
[training cutoff](machine-learning.md#training-with-completed-return-labels)
to limit training to labels completed before the decision date. A
Dask-compatible client enables parallel scheduling. The caller manages
the client.

## RunningSetting

| Parameter | Meaning |
| --- | --- |
| `lbound` / `ubound` | Global values or per-code bound dictionaries; dictionaries support an `other` default |
| `weights_bandwidth` | Generate lower and upper bounds around benchmark weights |
| `bounds` | [Box constraints](portfolio-construction.md#box-and-linear-constraints) keyed by exposure name. With the default policy (`on_infeasible=None`), omitting `bounds` raises `TypeError` at the first decision, even for long-short runs. |
| `rebalance_method` | `risk_neutral`, `long_short` (`ls`), `mean_variance` (`mv`), `target_vol` (`tv`) |
| `executor` | Defaults to `NaiveExecutor`. Assign a replacement to `setting.executor` before calling `run` |
| `turn_over_target` | L1 turnover cap for risk-neutral rebalancing with previous holdings. With the default policy it covers the current candidate set. With an explicit policy it covers the whole portfolio. |
| `on_infeasible` | `"raise"`, `"relax_turnover"`, or `None` for the historical fallback |
| `target_vol` | Supply a nonnegative active-volatility target when selecting `target_vol` |

To run `risk_neutral` or `long_short` (`ls`) without exposure limits, pass
`bounds={}`.

With the locked dependencies on Python 3.9 (CVXPY 1.7.2) and 3.10 (CVXPY
1.7.5), `mean_variance` (`mv`) and `target_vol` (`tv`) require at least one
bound matching an exposure column. An empty mapping or one with no matching
names raises `ValueError: Invalid dimensions (0,).` at the first decision.
Use the `total` bound above only if the portfolio should match the sum of
the candidates' benchmark weights.

For ranked construction, call [`er_portfolio_analysis`](factor-analysis.md#factor-combination-analysis)
with `method="rank"`, `use_rank` and a benchmark. `Strategy.run` does not
forward the required `use_rank` option. Mean-variance and target-volatility
methods use the factor risk model fetched through `DataMeta.risk_model`.

`Strategy.run` accepts individual executors and `ExecutionPipeline`.

### Return feedback

The strategy updates current holdings immediately. It queues each simple
portfolio return and the gross leverage that generated it. Before the next
decision, it releases pending updates in decision order. The latest
`label_end_date` among nonzero holdings must be strictly earlier than the
decision date. For example, if two holdings finish on January 7 and 8,
the first eligible daily decision is January 9. An all-cash decision has a
known zero return on its decision date.

When a data provider omits a held security's end date, the strategy logs a
warning and defers that update and all subsequent updates. After the final
decision it passes any remaining returns to the executor for bookkeeping.
These updates cannot affect historical positions. To enable in-run volatility
scaling, supply [actual return window end dates](databases.md#forward-return-window-end-dates).

### Turnover limits and solver failure

Explicit policies and diagnostics require `rebalance_method="risk_neutral"`
and an unseeded `NaiveExecutor`, which is the default executor. An unsupported
combination raises `ValueError` before data loading.

With `on_infeasible=None` or an omitted policy, the risk-neutral solver
applies a positive cap to weight changes among current candidates. The
executor also counts liquidation of holdings that leave the candidate set,
so actual turnover can exceed the cap even when the initial solve succeeds.
A zero cap is treated as uncapped. If construction raises
`PortfolioBuilderException`, the strategy retries without the cap.

Both explicit policies accept a nonnegative finite cap, including zero,
or `None` for an uncapped solve. They skip the cap on the first rebalance
from cash. On later rebalances, the cap covers the sum of absolute weight
changes across both old and new holdings. The strategy first reserves the
absolute weight of each exiting holding. If the exit turnover exceeds the
cap by more than `1e-6`, the precheck reports `infeasible`. Otherwise the
solver uses the remaining budget, floored at zero.

- With `on_infeasible="raise"`, a failed attempt ends the run.
- With `on_infeasible="relax_turnover"`, a capped attempt that reports exactly
  `infeasible`, including from the exit precheck, is retried once with the
  turnover cap removed. The retry keeps all asset bounds and exposure
  constraints. The configured cap applies again on the next rebalance.

For example, start with weights of 0.5 in A and B. At the next rebalance,
the candidates are B and C, the required net weight is 0.5, and the turnover
cap is 0.5. If the score favors C, the default policy can move to 0.25 in B
and 0.25 in C for actual turnover of about 1.0, including the sale of A.
Both explicit policies reserve the full cap to sell A, so B stays at 0.5,
C stays at zero, and actual turnover is about 0.5.

Under an explicit policy, `optimal` and `optimal_inaccurate` are accepted
only if weights are finite and asset bounds, original-unit exposures
(`weights @ exposure`), and any applicable total turnover cap pass an
absolute tolerance of `1e-6`. A failed check reports `constraint_violation`.
`infeasible_inaccurate`, `unbounded`, other solver failures, and raised
solver exceptions all end the run. A `PortfolioBuilderException` for a
failed status exposes `trade_date` (UTC decision time), `status`,
`initial_status`, and `solver_status` (which can be `None` after a precheck).
Raised solver exceptions keep their original type.

## Outputs

`run` returns `(returns, positions)` as Arrow tables. With
`return_diagnostics=True`, the tuple is `(returns, positions, diagnostics)`.

### returns

The first row is the initial zero point on the first processed rebalance date. Scheduled dates with no rows after the data joins are skipped. Returns and turnover from each rebalance are recorded on the next processed rebalance date. For the final rebalance, the output date is calculated by advancing the last processed date by the configured frequency on the China SSE calendar.

These are reporting dates. The strategy requests its underlying security and
index returns with `horizon=map_freq(freq)` and `offset=1`. See
[SQL forward return windows](databases.md#forward-return-window-end-dates).

- `returns`: portfolio logarithmic return, calculated by weighting simple
  security returns and converting the result back to a log return.
- `turn_over`: execution turnover.
- `leverage`: sum of absolute weights.
- `benchmark_returns`: benchmark logarithmic return.
- `excess_return`: portfolio return minus leverage-adjusted benchmark return.

### positions

The strategy stamps executed holdings with the current decision date even
when an executor keeps the previous weights. It matches `benchmark_weight`
and `dx` by code. A retained holding outside the current candidates has a
null benchmark weight and triggers a separate return query by code.

A missing or nonfinite return for a nonzero holding raises `ValueError` with
the decision date and code. A zero-weight row can have a null return without
affecting portfolio performance.

### diagnostics

The optional diagnostics table has one row per processed decision,
sorted by that decision's `trade_date`. All fields except
`turn_over_limit` are non-null.

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `trade_date` | `timestamp[us, tz=UTC]` | Decision date |
| `initial_status` | `string` | Initial solver status or `infeasible` from the exit precheck |
| `final_status` | `string` | Successful solver status after any retry |
| `turn_over_limit` | `float64` | Configured cap, even when skipped |
| `turn_over_applied` | `bool` | Initial attempt used the cap within the policy's scope, including the exit precheck under an explicit policy |
| `retried` | `bool` | A second attempt ran |
| `turn_over_relaxed` | `bool` | A retry removed an initially applied cap |
| `turn_over` | `float64` | Actual execution turnover |
| `exit_turn_over` | `float64` | Summed absolute weights of exiting holdings |
| `turn_over_precheck_failed` | `bool` | Under an explicit policy, exit turnover exceeded the cap by more than the tolerance |

Requesting diagnostics with `on_infeasible=None` records the historical
path, including any fallback. On that path, `turn_over_applied=True`
can appear alongside actual turnover above `turn_over_limit` because the
cap applies to current candidates and execution also counts exits.
If the run fails, it raises without returning partial results. The
[complete backtest notebook][complete-backtest] shows a ranked workflow
with local Parquet data and the lower-level backtesting APIs.

[complete-backtest]: <../notebooks/Step By Step 06 - Complete Backtest.ipynb>

Save outputs with:

```python
from alphamind.data import write_parquet

write_parquet(returns, "backtest_returns.parquet")
write_parquet(positions, "backtest_positions.parquet")
```

## Intraday bar backtesting

`run_intraday_backtest(bars, targets, *, transaction_cost_bps=0.0, return_fills=False)`
accepts Arrow tables, record batches, batch readers or objects whose
`to_pyarrow()` returns one of these. By default it returns
`(performance, positions)` as Arrow tables. Set `return_fills=True` to
include [intraday fills](#intraday-fills) as a third table.

| Input | Required columns |
| --- | --- |
| `bars` | `timestamp` is a timezone-aware Arrow timestamp labeling the end of the bar. `code` is a string. `open` and `close` are finite positive prices. |
| `targets` | `timestamp` is a timezone-aware Arrow timestamp labeling the bar at whose close the target becomes available. `code` is a string. `weight` is a finite numeric target as a fraction of portfolio value. |

Both tables can arrive unsorted. Each must contain at most one row per `(timestamp, code)`. Input timestamps are normalized to UTC at nanosecond resolution. Target timestamps must match a timestamp in `bars`.

The ordered timestamps in `bars` define the simulation clock. A target available at bar close fills at the open of the next supplied bar, including across a lunch break or overnight. A target on the final bar expires. Supply a common, non-overlapping bar grid across securities so the next bar opens at or after the signal time. A timestamp missing for every security is indistinguishable from a scheduled gap in the input.

Targets at each signal timestamp form a complete portfolio snapshot. Any previously held security omitted from the snapshot is liquidated, and a snapshot of zero weights can close the entire portfolio. Between rebalances, the portfolio carries the same quantities and cash. A missing price for a held security or a nonzero target raises `ValueError`. Unheld securities may have sparse bars. An empty targets table with the required schema produces a cash-only run.

The simulation starts with cash and a NAV of `1.0`. Rebalancing sizes target
exposures using the portfolio's opening NAV before costs. Turnover is the
sum of absolute traded notionals divided by that NAV. Supply a finite,
nonnegative `transaction_cost_bps`. The cost as a fraction of opening NAV is
`turn_over * transaction_cost_bps / 10_000`.

The portfolio marks holdings to market at each close and raises `ValueError` if NAV cannot remain finite and positive. Negative weights and exposures above NAV are allowed under a cash accounting model without financing or borrow fees. Fills assume sufficient liquidity at the supplied open and use a single proportional cost. Market-specific order, liquidity, and settlement rules are outside this model.

| Output | Columns |
| --- | --- |
| `performance` | `timestamp` is the bar close. `signal_timestamp` identifies the applied target and is null on bars without an applied target. `return` is the net simple return from the previous close, with zero on the first bar. `nav` is closing NAV, `turn_over` and `transaction_cost` use the opening NAV basis described above, and `leverage` is the closing gross exposure divided by closing NAV. |
| `positions` | `timestamp`, `code`, and closing `weight`, expressed as a fraction of closing NAV. Only nonzero holdings appear. |

```python
from datetime import datetime, timezone

import pyarrow as pa

from alphamind.api import run_intraday_backtest

first = datetime(2026, 1, 5, 1, 31, tzinfo=timezone.utc)
second = first.replace(minute=32)
third = first.replace(minute=33)
bars = pa.table(
    {
        "timestamp": [first, second, third],
        "code": ["A", "A", "A"],
        "open": [100.0, 100.0, 106.0],
        "close": [100.0, 105.0, 110.0],
    }
)
targets = pa.table({"timestamp": [first], "code": ["A"], "weight": [1.0]})
performance, positions = run_intraday_backtest(bars, targets, transaction_cost_bps=5.0)

assert performance["signal_timestamp"].to_pylist() == [None, first, None]
assert abs(performance["nav"][-1].as_py() - 1.0995) < 1e-12
assert positions.num_rows == 2
```

Load stored bars and targets with `read_parquet` and save each output with `write_parquet`. Preserve the timestamp timezone in the Parquet schema. Generate target weights upstream from factors, prices, and risk exposures that were available at the signal time. The daily SQL strategy and its model-training pipeline use their existing trading-date schedule. See [Arrow and files](arrow-data.md) for Parquet usage.

For daily performance, assign each closing timestamp to its trading session and compound the net simple returns as `prod(1 + r) - 1`, where `r` is the series of bar returns. For risk attribution, align security returns and exposures by full timestamp and code before passing them to the existing Arrow analysis functions, which expect the time key to be named `trade_date`. To reconcile with the reported bar return, calculate P&L up to the open using the incoming holdings and P&L from the open to the close using the post-trade holdings. Divide both contributions and the fee by the previous closing NAV. See [Performance, turnover, and risk attribution](performance-attribution.md).

### Intraday fills

Both the Arrow and SQL functions accept the keyword-only boolean
`return_fills`. Other types raise `ValueError`. With `True` the result is
`(performance, positions, fills)`. The first two tables are unchanged.

Each fill records one nonzero net trade per security at the **open** of
the execution bar. Use that bar's **end** label to join fills to performance.
For example, a signal at 09:31 that trades at the open of the bar ending at
09:32 has `signal_timestamp` 09:31 and `timestamp` 09:32.

| Column in output order | Arrow type | Meaning |
| --- | --- | --- |
| `timestamp` | `timestamp[ns, tz=UTC]` | End of the execution bar |
| `signal_timestamp` | `timestamp[ns, tz=UTC]` | End of the previous supplied bar, when the target became available |
| `code` | `string` | Security traded |
| `fill_price` | `float64` | Security's opening price on the execution bar |
| `quantity_delta` | `float64` | Signed quantity traded, `notional_delta / fill_price` |
| `notional_delta` | `float64` | Signed trade amount, `target_weight * open_nav - incoming_quantity * fill_price` |
| `open_nav` | `float64` | Portfolio NAV at the open before trades and fees, shared by every fill on the bar |
| `fee` | `float64` | Nonnegative fee amount, `abs(notional_delta) * (transaction_cost_bps / 10_000)` |

Rows are unique and sorted by `(timestamp, code)` ascending. Buys and short
covers have positive deltas. Sales and short sales have negative deltas.
A reversal produces one net trade. An omitted holding has target weight zero.
The replay skips only exact zeros, so small floating-point residuals can
produce fills.

A signal can appear in `performance` without generating a trade. Bars with
no trades and signals that expire at the end of the replay generate no fill
rows. An empty `fills` table retains the full schema above. See
[Reconcile intraday fills](performance-attribution.md#reconcile-intraday-fills)
for an example that recovers turnover and costs from the individual trades.

## Intraday backtesting from databases

`run_sql_intraday_backtest(engine, start, end, *, strategy_id, bar_set_id=1, transaction_cost_bps=0.0, return_fills=False)`
reads bars and precomputed target weights from the selected backend and runs
the same simulation as `run_intraday_backtest`. The default result contains
the performance and closing-position tables. With `return_fills=True`, replay
computes the third table from the selected data without additional SQL tables.

The selected bars and targets both lie in the inclusive `[start, end]` range. The simulation begins in cash at the first bar in that range, with NAV of `1.0`. Include the next bar in the range to execute a target from the preceding bar. A target on the final selected bar expires, even when the database contains later bars. When both inputs for the range are empty, all requested tables have zero rows and retain their schemas.

Set `ALPHAMIND_MYSQL_URI`, `ALPHAMIND_POSTGRES_URI`, or `ALPHAMIND_CLICKHOUSE_URI` to an empty development database. Enable the `clickhouse` extra for ClickHouse. The example runs for each configured backend, creates the intraday tables, writes two bars and one target, then checks the net closing NAV after a five-basis-point fee. See [Database Engines](databases.md) for connection settings.

```python
import os
from datetime import datetime, timezone

import pyarrow as pa

from alphamind.api import run_sql_intraday_backtest
from alphamind.data.engines.sqlengine.mysql import SqlEngine as MySQLEngine
from alphamind.data.engines.sqlengine.postgres import SqlEngine as PostgresEngine

start = datetime(2026, 1, 5, 1, 31, tzinfo=timezone.utc)
end = start.replace(minute=32)
bars = pa.table(
    {
        "timestamp": [start, end],
        "code": ["A", "A"],
        "open": [100.0, 100.0],
        "close": [100.0, 105.0],
    }
)
targets = pa.table({"timestamp": [start], "code": ["A"], "weight": [1.0]})


def replay(engine):
    engine.create_intraday_tables()
    engine.write_intraday_bars(bars, bar_set_id=10, mode="upsert")
    engine.write_intraday_targets(targets, strategy_id=1, bar_set_id=10, mode="upsert")
    performance, positions, fills = run_sql_intraday_backtest(
        engine,
        start,
        end,
        strategy_id=1,
        bar_set_id=10,
        transaction_cost_bps=5.0,
        return_fills=True,
    )
    assert performance["signal_timestamp"].to_pylist() == [None, start]
    assert abs(performance["nav"][-1].as_py() - 1.0495) < 1e-12
    assert positions.num_rows == 1
    assert fills["timestamp"].to_pylist() == [end]
    assert fills["signal_timestamp"].to_pylist() == [start]
    assert fills["fill_price"].to_pylist() == [100.0]
    assert fills["fee"].to_pylist() == [0.0005]
    return performance, positions, fills


if "ALPHAMIND_MYSQL_URI" in os.environ:
    with MySQLEngine(os.environ["ALPHAMIND_MYSQL_URI"], factor_tables=[]) as engine:
        mysql_performance, mysql_positions, mysql_fills = replay(engine)

if "ALPHAMIND_POSTGRES_URI" in os.environ:
    with PostgresEngine(os.environ["ALPHAMIND_POSTGRES_URI"], factor_tables=[]) as engine:
        postgres_performance, postgres_positions, postgres_fills = replay(engine)

if "ALPHAMIND_CLICKHOUSE_URI" in os.environ:
    from alphamind.data.engines.sqlengine.clickhouse import SqlEngine as ClickHouseEngine

    with ClickHouseEngine(os.environ["ALPHAMIND_CLICKHOUSE_URI"]) as engine:
        clickhouse_performance, clickhouse_positions, clickhouse_fills = replay(engine)
```

Choose a `bar_set_id` matching the bar grid and a `strategy_id` matching the target series you intend to replay. See [Intraday bar and target storage](databases.md#intraday-bar-and-target-storage) for model names, write modes, and Arrow reads.

## Backtesting considerations

- Define the return holding period and rebalancing frequency explicitly, and do not mistake overlapping windows for independent samples.
- Check that forward returns are complete; database interfaces remove incomplete windows.
- Include transaction costs, tradability, and suspension rules in research assumptions. The database `Strategy` reports gross returns, and `run_intraday_backtest` applies the configured proportional fee.
- Save model dates, input data, and holdings so results remain auditable.

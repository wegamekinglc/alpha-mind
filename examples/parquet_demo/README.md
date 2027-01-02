# Full-Featured Parquet Demo

`demo.py` is an offline, deterministic, end-to-end research example. It generates synthetic data, does not connect to a database, and does not use pandas. Arrow tables and Parquet files are used to exchange tabular data between every stage.

## Running the demo

From the repository root:

```bash
uv sync --frozen --group dev
uv run python examples/parquet_demo/demo.py --output /tmp/alpha-mind-parquet-demo
```

Without `--output`, artifacts are written to `examples/parquet_demo/output/`. Repeated runs overwrite artifacts with the same names and retain other files. Use a fresh directory for the 20-artifact check below because the manifest includes every Parquet file under the output directory except `manifest.parquet`.

## Workflow and code entry points

| Function | Purpose |
| --- | --- |
| `create_inputs` | Generate the research panel, risk exposures, covariance, idiosyncratic variance, and trading calendar |
| `calculate_features` | Calculate ranks, percentiles, three-day means, and one-day lags with calc-flow |
| `process_features` | Winsorize, standardize, SIZE-neutralize, and restandardize each trading-day cross-section |
| `train_and_predict` | Use [walk-forward validation](../../docs/machine-learning.md#walk-forward-validation) to fit a linear regression on 250 cross-sections and predict the final date. The preceding date's return ends on the prediction date and is excluded from training. |
| `run_file_backtest` | Run a 252-period ranked portfolio, select 500 securities per period, apply execution-threshold controls, and calculate returns and turnover |
| `optimize_latest` | Build a factor risk model and solve a mean-variance portfolio with total-weight and SIZE constraints |
| `analyze_results` | Calculate four-quantile returns, industry settlement, security-level risk attribution, and daily portfolio attribution |
| `write_manifest` | Summarize the paths and row counts of every functional artifact |

The synthetic data contains 254 trading days and 3,000 securities. The three-day window excludes the first two dates from subsequent training and backtesting, so the actual backtest contains 252 trading days and 756,000 holding records.

The daily backtest ranks the score `0.6 * momentum + 0.4 * value` and
uses an [absolute turnover threshold](../../docs/execution.md#thresholdexecutor)
of 0.02. The separate final-date optimization uses the model predictions.
`mean_variance_builder` returns weights for `optimal` and `optimal_inaccurate`
and raises `PortfolioBuilderException` for other solver statuses. Check
[constraint residuals](../../docs/portfolio-construction.md#feasibility-and-status)
before using an inaccurate solution.

The `dx` label is the log return from each decision date's close to the next
trading day's close. The last decision uses a separately seeded synthetic
next-day return for its label; that extra day does not add a price or feature
row to the research panel. The demo's threshold-execution loop reports the
log of one plus the executed portfolio's weighted simple return. Security
settlement and return contributions use simple returns. The four quantiles
in `analysis/quantile_returns.parquet` average the log returns directly.
The file `analysis/risk_contributions.parquet` holds active factor
exposures for the final date.

## Separate research study

Run the [model comparison](research.py) with a fresh output directory.

```bash
uv run --frozen python examples/parquet_demo/research.py --output /tmp/alpha-mind-study
```

This smaller study writes its own panel, development and holdout trials,
portfolio ledgers and diagnostics. In `development/cpcv/`, compare
`performance.parquet` (successive targets) with `drifted.parquet`
(holdings after returns and fees) by `trial_id`, `path_id` and `trade_date`.
Both use the same top 12 securities and 10 bp rate. The
[study guide](../../docs/research-validation.md#reproduce-the-offline-study)
describes the other outputs.

The CPCV trial sets explicit synthetic times in `predictions.parquet`.
Features arrive at the close (07:00 UTC) and decisions follow at 07:01.
The target is the forward log return `dx` itself, so both become available
at 07:00 UTC on the next trading day. The drifted replay sets
`return_available_at_col="label_available_at"` to [check that release](../../docs/research-validation.md#check-return-publication-times)
before the next decision on each path. Close-to-close returns measure
performance here. The study does not simulate fills at those prices.
Walk-forward trials retain their date-only cutoffs.

## The 20 functional artifacts

```text
input/research.parquet
input/risk_exposure.parquet
input/factor_covariance.parquet
input/specific_risk.parquet
calendar/schedule.parquet
features/calculated.parquet
features/processed.parquet
model/predictions.parquet
backtest/positions.parquet
backtest/returns.parquet
backtest/turnover.parquet
portfolio/optimized.parquet
portfolio/executed.parquet
portfolio/execution.parquet
portfolio/evolved.parquet
analysis/quantile_returns.parquet
analysis/settlement.parquet
analysis/security_attribution.parquet
analysis/risk_contributions.parquet
analysis/return_attribution.parquet
```

A `manifest.parquet` file is also generated. Its `artifact` and `rows` columns record the 20 items above.

## Key result checks

```python
import pyarrow.compute as pc
from alphamind.data import read_parquet

root = "/tmp/alpha-mind-parquet-demo"
manifest = read_parquet(f"{root}/manifest.parquet")
optimized = read_parquet(f"{root}/portfolio/optimized.parquet")
returns = read_parquet(f"{root}/backtest/returns.parquet")
positions = read_parquet(f"{root}/backtest/positions.parquet")
attribution = read_parquet(f"{root}/analysis/return_attribution.parquet")

assert manifest.num_rows == 20
assert optimized.num_rows == 3000
assert abs(pc.sum(optimized["weight"]).as_py() - 1.0) < 1e-8
assert returns.num_rows == 252
selected = positions.filter(pc.greater(positions["weight"], 0.0))
counts = selected.group_by("trade_date").aggregate([("weight", "count")])
assert counts.num_rows == 252
assert set(counts["weight_count"].to_pylist()) == {500}
assert attribution.num_rows == 1
```

## Align releases before ranking

The demo generates one value per security and day. If your data includes
revisions, use [point-in-time feature alignment](../../docs/arrow-data.md#point-in-time-feature-alignment)
before `calculate_features` and `process_features`. Keep the actual availability
time of each release. On Monday, B decides at 08:00 UTC and the other three
securities decide at 09:00. Rank Friday's observations using only releases
visible to the whole market at 08:00.

```python
from datetime import date, datetime, timedelta, timezone

import pyarrow as pa

from alphamind.data import Transformer, join_point_in_time
from alphamind.data.arrow import drop_nulls
from alphamind.formula import CSRank

friday = date(2026, 12, 4)
monday = date(2026, 12, 7)
cutoff = datetime(2026, 12, 7, 8, tzinfo=timezone.utc)
earlier = cutoff - timedelta(hours=1)
later = cutoff + timedelta(hours=1)
decisions = pa.table(
    {
        "trade_date": [monday] * 4,
        "code": ["D", "B", "C", "A"],
        "decision_at": [later, cutoff, later, later],
    }
)
versions = pa.table(
    {
        "code": ["A", "C", "D", "A", "C"],
        "observation_date": [friday] * 5,
        "available_at": [later, cutoff, earlier, cutoff, earlier],
        "raw_value": [5.0, None, 10.0, 20.0, 30.0],
    }
)

options = dict(feature_columns=["raw_value"], max_age_days=3)
individual = join_point_in_time(decisions, versions, **options)
assert individual["raw_value"].to_pylist() == [10.0, None, None, 5.0]
assert "cutoff_at" not in individual.column_names

aligned = join_point_in_time(decisions, versions, cutoff_by=["trade_date"], **options)
assert aligned["code"].to_pylist() == ["D", "B", "C", "A"]
assert aligned["decision_at"].equals(decisions["decision_at"])
assert aligned["cutoff_at"].to_pylist() == [cutoff] * 4
assert aligned["raw_value"].to_pylist() == [10.0, None, None, 20.0]
assert aligned["observation_date"].to_pylist() == [friday, None, friday, friday]
assert aligned["available_at"].to_pylist() == [earlier, None, cutoff, cutoff]

expired = join_point_in_time(decisions, versions, feature_columns=["raw_value"], max_age_days=2)
assert expired["available_at"].null_count == decisions.num_rows

inputs = aligned.select(["trade_date", "code", "raw_value"])
rankable = drop_nulls(inputs, ["raw_value"])
ranked = Transformer({"code": "code", "rank": CSRank("raw_value")}).transform("code", rankable)
assert ranked["code"].to_pylist() == ["A", "D"]
assert ranked["rank"].to_pylist() == [2.0, 1.0]
```

Monday is three calendar days after Friday. A limit of three includes the
observations and a limit of two excludes them, even though the releases
arrived on Monday. B has no version, yet its decision sets the shared cutoff.
The default join sees A's 09:00 revision to 5. The grouped join keeps 20,
so A ranks above D. C's 08:00 revision replaces 30 with null and retains
its observation date and release time.

The example keeps `aligned` for auditing and excludes missing values from
the ranking. Selecting just the keys and feature keeps the unsupported
nanosecond timestamp out of calc-flow. For `CSRank`, `Transformer` sorts by
`trade_date` and `code` and ranks within each day. Returning the code with
its rank keeps the results identifiable after sorting.

## Backtest your own ranked panel

If your scores are already computed, supply a panel and a holding-period
schedule. Run this example with the project's Python environment. The
unsorted sample has a score tie at the first selection boundary, a missing
return for an unselected security, and an explicit final period end.

```python
from datetime import date
from math import isclose, log1p

import pyarrow as pa

from alphamind.data import write_parquet
from alphamind.strategy import run_rank_backtest

first = date(2026, 1, 5)
second = date(2026, 1, 6)
last_end = date(2026, 1, 8)
panel = pa.table(
    {
        "trade_date": [second, first, first, second, first, second],
        "code": ["000003", "000003", "000002", "000001", "000001", "000002"],
        "score": [2.0, 1.0, 3.0, 0.0, 1.0, 3.0],
        "dx": [log1p(0.04), None, log1p(-0.10), None, log1p(0.20), log1p(0.02)],
    }
)
schedule = pa.table({"trade_date": [second, first], "period_end": [last_end, second]})

returns, positions = run_rank_backtest(panel, schedule, top_n=2)
assert positions["code"].to_pylist() == ["000001", "000002", "000002", "000003"]
assert returns["turn_over"].to_pylist() == [1.0, 1.0]
assert isclose(returns["return"][0].as_py(), log1p(0.05))
assert returns["period_end"][-1].as_py().date() == last_end

write_parquet(panel, "rank-example/panel.parquet")
write_parquet(schedule, "rank-example/schedule.parquet")
```

On Linux with supported atomic publication, use the same inputs with
the installed command:

```bash
uv run alphamind backtest-parquet --panel rank-example/panel.parquet \
    --schedule rank-example/schedule.parquet --top-n 2 --output rank-example/results
```

Choose a new output directory on each run. The command publishes
`returns.parquet` and `positions.parquet` together. For platform support,
date rules, and the log-return calculation, see
[Ranked backtesting with Parquet](../../docs/parquet-backtesting.md).

## Compare gross and net ranked returns

This standalone example starts in cash, buys A, then sells A to buy B.
All security returns are zero, so the change in NAV comes entirely from
[transaction costs](../../docs/parquet-backtesting.md#target-turnover-and-transaction-costs).
The two decisions have turnover 1 and 2. At 10 basis points per unit of
turnover, the portfolio retains `0.999 * 0.998 = 0.997002` of its initial NAV.

```python
from datetime import datetime, timezone
from math import exp

import pyarrow as pa

from alphamind.api import portfolio_report, run_rank_backtest
from alphamind.data import write_parquet

first, second, end = "2026-12-07", "2026-12-08", "2026-12-09"
panel = pa.table(
    {
        "trade_date": [first, first, second, second],
        "code": ["A", "B", "A", "B"],
        "score": [2, 1, 1, 2],
        "dx": [0.0] * 4,
    }
)
schedule = pa.table({"trade_date": [first, second], "period_end": [second, end]})
gross, holdings = run_rank_backtest(panel, schedule, top_n=1)
net, positions = run_rank_backtest(panel, schedule, top_n=1, transaction_cost_bps=10)
assert positions.equals(holdings)
assert positions["code"].to_pylist() == ["A", "B"]
assert net.column_names == gross.column_names + ["gross_return", "transaction_cost"]
assert net["gross_return"].equals(gross["return"])
assert net["turn_over"].to_pylist() == [1.0, 2.0]
assert net["transaction_cost"].to_pylist() == [0.001, 0.002]
assert abs(exp(sum(net["return"].to_pylist())) - 0.997002) < 1e-12

decision = datetime(2026, 12, 7, 7, 1, tzinfo=timezone.utc)
release = datetime(2026, 12, 8, 7, 0, tzinfo=timezone.utc)
timed = positions.append_column("decision_at", pa.array([decision, decision.replace(day=8)]))
returns = panel.append_column("published_at", pa.array([release, None, None, None]))
drifted = portfolio_report(
    timed,
    returns,
    schedule=net.select(["trade_date", "period_end"]),
    turnover_basis="drifted",
    return_available_at_col="published_at",
    transaction_cost_bps=10,
)["performance"]
assert abs(drifted["turn_over"][1].as_py() - (1 + 1 / 0.999)) < 1e-12
assert abs(drifted["nav"][-1].as_py() - 0.997001) < 1e-12

write_parquet(panel, "rank-costs/panel.parquet")
write_parquet(schedule, "rank-costs/schedule.parquet")
```

The [drifted report](../../docs/research-validation.md#turnover-after-market-moves)
uses only the typed dates from `net`. Both names share one decision time
per date. A's return arrives one minute before the switch to B. It must
pass the check even though the strategy sells A. Unselected rows and
the final date need no release value. The report recomputes fees from the trades.
The first fee leaves NAV at 0.999 while A is still worth 1. Selling A
and investing 0.999 in B gives turnover `1 / 0.999 + 1` even at flat prices.

From the same working directory, run the installed CLI on Linux with a
fresh output path. The command below produces six return columns. An
explicit zero keeps all six columns and charges no fees. Omitting the
option restores the original four columns with gross log returns.

```bash
uv run alphamind backtest-parquet --panel rank-costs/panel.parquet \
    --schedule rank-costs/schedule.parquet --top-n 1 --transaction-cost-bps 10 \
    --output rank-costs/net
```

Back in the same Python session, compare both published tables.

```python
from alphamind.data import read_parquet

assert read_parquet("rank-costs/net/returns.parquet").equals(net)
assert read_parquet("rank-costs/net/positions.parquet").equals(positions)
```

## Using your own Parquet data

The full demo command regenerates all inputs. To use your own panel, write the input files and call the downstream stage functions from your own driver. For delayed or revised features, [align releases](#align-releases-before-ranking) before writing the panel and keep the release history separately.

1. Write the panel to `input/research.parquet` with `write_parquet`. Use the [input schema](../../docs/setup.md#input-data), with one row per `(trade_date, code)` and rows sorted by date and code. Supply a forward return for every row you intend to settle.
2. Adapt the expression dictionary in `calculate_features` and keep `FEATURES` aligned with the resulting signal names. Process each date's cross-section independently in `process_features`.
3. Before calling `optimize_latest`, supply the matching exposure, covariance, and specific-risk files. Align expected returns, benchmark weights, bounds, and risks by code.
4. Adjust `N_SELECTED` to fit each day's eligible universe. `run_file_backtest`
   matches executed holdings to the current day's returns by `code`. If the
   threshold executor keeps an earlier portfolio, every security still held
   needs a finite return, including any name that has left the selection
   universe. A missing return for a nonzero weight fails the NAV check.

Real research also requires handling missing values, trading suspensions, listings and delistings, transaction costs, risk time horizons, and out-of-sample validation. This example demonstrates the API and data flow; it is not investment advice or a promise of returns.

## Automated verification

```bash
uv run pytest tests/examples/test_parquet_demo.py -q
```

The test executes the same command users run in a subprocess and verifies the file manifest, asset count, optimized weight sum, 252-period backtest, 500 holdings per period, and attribution fields.

Related documentation: [Setup](../../docs/setup.md), [Factor Expressions](../../docs/factor-expressions.md), [Portfolio Construction](../../docs/portfolio-construction.md), and [Performance Attribution](../../docs/performance-attribution.md).

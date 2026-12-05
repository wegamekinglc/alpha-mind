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
| `train_and_predict` | Train a linear regression on the first 251 valid cross-sections and predict the final cross-section |
| `run_file_backtest` | Run a 252-period ranked portfolio, select 500 securities per period, apply execution-threshold controls, and calculate returns and turnover |
| `optimize_latest` | Build a factor risk model and solve a mean-variance portfolio with total-weight and SIZE constraints |
| `analyze_results` | Calculate four-quantile returns, industry settlement, security-level risk attribution, and daily portfolio attribution |
| `write_manifest` | Summarize the paths and row counts of every functional artifact |

The synthetic data contains 254 trading days and 3,000 securities. The three-day window excludes the first two dates from subsequent training and backtesting, so the actual backtest contains 252 trading days and 756,000 holding records.

The `dx` label is the log return from each decision date's close to the next
trading day's close. The last decision uses a separately seeded synthetic
next-day return for its label; that extra day does not add a price or feature
row to the research panel. The demo's threshold-execution loop reports the
weighted sum of those security log returns on each decision date.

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

## Using your own Parquet data

The full demo command regenerates all inputs. To use your own panel, write the input files and call the downstream stage functions from your own driver.

1. Write the panel to `input/research.parquet` with `write_parquet`. Use the [input schema](../../docs/setup.md#input-data), with one row per `(trade_date, code)` and rows sorted by date and code. Supply a forward return for every row you intend to settle.
2. Adapt the expression dictionary in `calculate_features` and keep `FEATURES` aligned with the resulting signal names. Process each date's cross-section independently in `process_features`.
3. Before calling `optimize_latest`, supply the matching exposure, covariance, and specific-risk files. Align expected returns, benchmark weights, bounds, and risks by code.
4. Adjust the backtest's selection count and its handling of changing universes. The demo uses the same securities in the same order every day and multiplies executed weights and returns row by row.

Real research also requires handling missing values, trading suspensions, listings and delistings, transaction costs, risk time horizons, and out-of-sample validation. This example demonstrates the API and data flow; it is not investment advice or a promise of returns.

## Automated verification

```bash
uv run pytest tests/examples/test_parquet_demo.py -q
```

The test executes the same command users run in a subprocess and verifies the file manifest, asset count, optimized weight sum, 252-period backtest, 500 holdings per period, and attribution fields.

Related documentation: [Setup](../../docs/setup.md), [Factor Expressions](../../docs/factor-expressions.md), [Portfolio Construction](../../docs/portfolio-construction.md), and [Performance Attribution](../../docs/performance-attribution.md).

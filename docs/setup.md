# Setup and the Parquet Demo

## Requirements

- Python 3.9 or later; CI verifies Python 3.9, 3.10, 3.11, 3.12, 3.13, and 3.14.
- [uv](https://docs.astral.sh/uv/) for dependency synchronization, virtual environments, builds, and command execution.
- The local Parquet demo requires neither a database nor external market-data downloads.

Core dependencies installed by uv include PyArrow, ConnectorX, calc-flow-python, dal-python, cvxpy, SQLAlchemy, NumPy, and scikit-learn.

## Clone and install

```bash
git clone https://github.com/wegamekinglc/alpha-mind.git
cd alpha-mind
uv sync --frozen --group dev
```

`--frozen` uses the lockfile so the environment matches the project's locked resolution. The `dev` dependency group includes pytest, pytest-cov, and Ruff.

To use a published release in another project, run `uv add alpha-mind`
in that project. A development checkout can retain the last release's version
string. Check the Git revision when comparing features. For example, the
`alpha-mind-v2026.11.27.1` tag predates the `clickhouse` extra and
`run_walk_forward`.

To use this checkout with [ClickHouse](databases.md#clickhouse) from a
neighboring uv project, run the following command in that project. Adjust
the relative path to the clone as needed.

```bash
uv add --editable --extra clickhouse ../alpha-mind
```

Back in the Alpha-Mind repository, verify the import.

```bash
uv run python -c "import alphamind; print(alphamind.__version__)"
```

## Backtest your own Parquet files

Given a panel of decision-date scores and forward log returns plus an
explicit schedule, run:

```bash
uv run alphamind backtest-parquet --panel panel.parquet \
    --schedule schedule.parquet --top-n 2 --output rank-results
```

Use a new output path. The CLI's atomic publication requires Linux and a
filesystem that supports the required operation. Use `run_rank_backtest`
from Python to get the two Arrow tables on other supported platforms.
See the [rank backtest guide](parquet-backtesting.md) for input and output
details and the [two-period example](../examples/parquet_demo/README.md#backtest-your-own-ranked-panel)
for sample files you can generate locally.

## Run the Parquet demo with one command

```bash
uv run python examples/parquet_demo/demo.py
```

Output defaults to `examples/parquet_demo/output/`. A separate temporary directory is recommended for generated results:

```bash
uv run python examples/parquet_demo/demo.py --output /tmp/alpha-mind-parquet-demo
```

In a fresh output directory, the command prints `Created 20 Parquet artifacts`
and the manifest schema. [Read the manifest](#output-directory) to see the
file names and row counts. The example uses fixed random seeds. Small
floating-point differences between solvers are normal.

## Features covered by the demo

| Stage | Features used | Principal outputs |
| --- | --- | --- |
| Data preparation | Arrow schemas and Parquet I/O | `input/*.parquet` |
| Trading calendar | dal-python and `makeSchedule` | `calendar/schedule.parquet` |
| Factor calculation | calc-flow, `CSRank`, `CSQuantiles`, `MA`, and `SHIFT` | `features/calculated.parquet` |
| Factor preprocessing | Winsorization, standardization, and SIZE neutralization | `features/processed.parquet` |
| Machine learning | Walk-forward linear regression for the final date | `model/predictions.parquet` |
| File backtest | Daily factor ranking, threshold execution, returns, and turnover | `backtest/*.parquet` |
| Portfolio optimization | Mean-variance optimization with final-date predictions and a factor risk model | `portfolio/optimized.parquet` |
| Execution and drift | `NaiveExecutor`, turnover, and `evolve_positions` | `portfolio/executed.parquet`, `portfolio/execution.parquet`, `portfolio/evolved.parquet` |
| Factor evaluation | Four-quantile returns and industry settlement | `analysis/quantile_returns.parquet`, `analysis/settlement.parquet` |
| Risk attribution | Security and portfolio return contributions and active factor exposures | `analysis/*attribution.parquet`, `analysis/risk_contributions.parquet` |

The demo uses local Parquet files. Connection examples for MySQL, PostgreSQL, and ClickHouse are in the [database documentation](databases.md).

## Input data

The demo constructs a research panel with 254 trading days and 3,000 securities, for 762,000 rows. After the three-day window is formed, 252 backtesting days and 756,000 valid factor rows remain. Each ranked portfolio selects 500 securities. To [reuse the demo stages with your own data](../examples/parquet_demo/README.md#using-your-own-parquet-data), prepare the following Arrow columns:

| Column | Recommended type | Meaning |
| --- | --- | --- |
| `trade_date` | date or timestamp | Trading date |
| `code` | string | Security identifier |
| `close` | float64 | Price used by window expressions |
| `raw_momentum` | float64 | Raw momentum indicator |
| `raw_value` | float64 | Raw valuation indicator |
| `dx` | float64 | Next-period logarithmic return used as the training label and settlement return |
| `industry` | string | Industry group |
| `benchmark_weight` | float64 | Benchmark weight within the same cross-section |
| `BETA`, `SIZE` | float64 | Risk exposures |

Three additional risk inputs are used:

- `risk_exposure.parquet`: `trade_date`, `code`, and risk-factor columns.
- `factor_covariance.parquet`: the `Factor` row label and identically named risk-factor columns.
- `specific_risk.parquet`: `code` and `idsync`, where `idsync` is idiosyncratic variance rather than volatility.

In real research, ensure that each `(trade_date, code)` key occurs only once, security ordering is consistent across all matrices, and the benchmark weight sum matches the portfolio specification.

## Output directory

```text
output/
├── manifest.parquet
├── input/
├── calendar/
├── features/
├── model/
├── backtest/
├── portfolio/
└── analysis/
```

`manifest.parquet` records each artifact's relative path and row count. Read the manifest with:

```python
from alphamind.data import read_parquet

manifest = read_parquet("/tmp/alpha-mind-parquet-demo/manifest.parquet")
print(manifest.to_pylist())
```

Read any result with:

```python
positions = read_parquet("/tmp/alpha-mind-parquet-demo/portfolio/optimized.parquet")
returns = read_parquet("/tmp/alpha-mind-parquet-demo/backtest/returns.parquet")
```

See the [demo README](../examples/parquet_demo/README.md) for detailed fields and customization points.

## Verify the installation

```bash
uv run pytest tests/examples/test_parquet_demo.py -q
uv run ruff check .
uv run ruff format --check .
```

See the [development documentation](development.md#database-integration-tests)
for the optional database integration checks. Each backend uses its own
connection variable, and the ClickHouse checks require the `clickhouse` extra.

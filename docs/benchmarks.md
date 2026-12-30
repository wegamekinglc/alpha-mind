# Benchmarks and Scheduled Jobs

The benchmark command provides reproducible microbenchmarks covering preprocessing, ranked and percentage portfolios, full-history turnover, calc-flow, Parquet I/O, bar backtesting, and time-aware research. It prints a summary to the terminal and writes JSON and Markdown reports.

## Local execution

```bash
uv run alphamind-benchmarks --output benchmark-results
```

Quick smoke run:

```bash
uv run alphamind-benchmarks \
  --size 1000 \
  --samples 2 \
  --warmup 1 \
  --output benchmark-results
```

Select specific cases:

```bash
uv run alphamind-benchmarks \
  --case calc_flow \
  --case parquet \
  --samples 10 \
  --output benchmark-results
```

The original `--case` values are `winsorize`, `winsorize_grouped_interp`, `winsorize_grouped_interp_shuffled`, `winsorize_grouped_interp_sparse`, `standardize`, `neutralize`, `rank_build`, `percent_build`, `calc_flow`, `calc_flow_shift`, `turnover`, `parquet`, `backtest_daily`, and `backtest_intraday`.

## Research workloads

The default suite and scheduled job also include the following cases. Run
a subset by repeating `--case`.

```bash
uv run --frozen alphamind-benchmarks --size 10000 --samples 10 --warmup 3 \
    --case research_membership --case research_uniqueness \
    --case research_walk_forward --case research_cpcv --case research_importance \
    --case research_barriers --case research_portfolio \
    --case research_snapshot_float32 --case research_snapshot_float32_mixed \
    --case research_snapshot_float32_high --case research_snapshot_int64 \
    --case research_selection --case research_hrp \
    --output benchmark-results/research
```

The [factories](../src/alphamind/benchmarks/research.py) prepare seeded
Arrow data once, outside the timer. The original panel cases shuffle security rows
across up to 24 observed dates. A partial final security retains its own
shorter history. Training cases use two features and three-observation
labels. The last two cases use eight aligned strategy return streams.
No SQL calls, file output or input generation are timed in this group.

| Case | Timed work | Minimum rows |
| --- | --- | ---: |
| `research_membership` | Grouped rank with a changing membership mask, a lag of that rank and row alignment | 1 |
| `research_uniqueness` | Per-security overlap counts and mean-one event weights | 1 |
| `research_walk_forward` | Linear refits from 12 initial dates, four-date test blocks, fold-local uniqueness and daily IC | 16 |
| `research_cpcv` | Six groups, two held out, 15 purged refits, assembly and scoring of five paths | 16 |
| `research_importance` | Forward fits, within-date permutation, isolated-feature and drop-feature refits | 16 |
| `research_barriers` | First-touch search using close prices, 2% barriers and a five-observation horizon | 1 |
| `research_portfolio` | Integer key alignment of reversed risk rows, turnover, 10 bps fees, NAV and attribution | 1 |
| `research_snapshot_float32` | Snapshot report with independently shuffled holdings and returns, float32 codes from zero | 1 |
| `research_snapshot_float32_mixed` | Same report with 600,000 added to the upper half of the codes | 1 |
| `research_snapshot_float32_high` | Same report with float32 codes starting at 600,000 | 1 |
| `research_snapshot_int64` | Same report with int64 codes from zero | 1 |
| `research_selection` | Eight-block symmetric selection, 70 train/test complements and rank logits | 8 |
| `research_hrp` | Shared-calendar validation, covariance, clustering and recursive allocation | 2 |

The four snapshot cases vary only the security keys so that changes in Arrow
grouping and join costs are visible. Each uses UTC microsecond dates, batches
of up to 1,000 rows, rotating weights and 10 bps fees. The daily width is
`ceil(size / 100)`, with a partial final day if needed. Use `--size 10000`
and `--size 100000` for 100 days of 100 and 1,000 securities respectively.

For smoke tests below a case's minimum, the runner raises its input size
to the minimum and reports the actual size. Throughput counts original
panel rows once, including for CPCV. Selection and HRP count shared periods.
Compare the same case and row count across revisions. Use warmups to exclude
first-time compilation. Keep the raw timings to distinguish run-to-run noise
from reproducible changes.

## Grouped interpolation workloads

`winsorize_grouped_interp` and `winsorize_grouped_interp_shuffled` measure `NormalWinsorizer(method="interp").transform` on four columns with up to 100 integer groups. Both cases use the same fixed random values and multiplicative outliers. The ordered case places each group in a contiguous row block. The shuffled case applies one fixed permutation to both values and groups.

`winsorize_grouped_interp_sparse` fits 1,000 groups with distinct means and scales using seed 642. It shuffles rows from up to 100 groups spaced across the fitted index range. With `--size 20000`, it fits 200,000 rows and transforms 100 groups of 200 rows each. This case reveals work spent scanning for groups absent at transform time.

All three cases construct inputs, inject outliers, apply any permutation, and call `fit` before timing. Warm-up and measured calls run only `transform`. Both `--size` and throughput count transformed rows. The default suite and scheduled job include all three cases.

## Backtest workloads

```bash
uv run --frozen alphamind-benchmarks \
  --case backtest_daily --case backtest_intraday \
  --size 10000 --samples 10 --warmup 3 \
  --output benchmark-results/backtests
```

| Case | Market clock | Rebalance schedule |
| --- | --- | --- |
| `backtest_daily` | One bar per synthetic weekday with overnight and weekend gaps | Each closing target fills at the next session open |
| `backtest_intraday` | Five-minute bars within morning and afternoon trading blocks | A target every six observed bars fills at the next available open |

Both cases time Arrow validation and sorting, the replay of precomputed target weights with a five-basis-point fee, and the construction of returns and positions. Inputs are generated once before timing. `--size` and throughput count market price rows. The default suite and scheduled job include both cases.

The original `python -m alphamind.benchmarks.benchmarks` entry point also runs both backtest cases and writes their reports under `benchmark-results/backtests/legacy`.

### Reference measurements

The local reference run used Python 3.13.9 and PyArrow 24.0.0 on WSL2 with an Intel Core i9-13900HX, pinned to one logical CPU. Each case used three warm-ups and ten measured samples.

| Case | Median at 10,000 rows (ms) | Median at 480,000 rows (ms) |
| --- | ---: | ---: |
| `backtest_daily` | 3.913 | 161.570 |
| `backtest_intraday` | 2.618 | 102.782 |

## Strategy workloads

The default suite and scheduled job also exercise the [strategy factories](../src/alphamind/benchmarks/strategy.py).

```bash
uv run --frozen alphamind-benchmarks --case strategy_prepare --case strategy_run \
  --size 10000 --samples 10 --warmup 3 --output benchmark-results/strategy
```

- `strategy_prepare` calls `Strategy.prepare_backtest_data` on every sample with aligned in-memory factor, industry, benchmark, risk and forward-return tables.
- `strategy_run` prepares the data once before timing. Each sample calls `Strategy.run` with a fixed linear signal, long-short weights and a fresh naive executor. It includes rebalancing, turnover, settlement of executed holdings and construction of both output tables.

Both cases count decision rows. Each session contains up to `ceil(size / 100)` securities, with any partial session last. Sizes 10,000 and 100,000 give 100 sessions of 100 and 1,000 securities respectively. Scores rotate by security and session. Returns have a known next-session realization date. Input generation, database access and model fitting are outside the timer.

## Parameters

- `--size`: workload row count, defaulting to 10,000. It must be positive.
- `--samples`: number of measured runs, defaulting to 10. It must be positive.
- `--warmup`: number of warm-up runs, defaulting to 3. It may be zero.
- `--output`: result directory, defaulting to `benchmark-results`.
- `--case`: repeat to select multiple cases; all cases run by default.

## Result files

`results.json` contains:

- Schema version and UTC creation time.
- Git commit from `GITHUB_SHA` (recorded as `local` when unset) and the installed Alpha-Mind version.
- Python version and operating-system platform.
- Raw seconds, minimum, maximum, mean, and median for every case.
- Rows processed per second, calculated from the median.

`summary.md` provides a table suitable for CI or pull requests. Performance comparisons should use identical Python versions, dependencies, hardware, and parameters. Prefer medians and inspect dispersion as well.

## Scheduled workflow

`.github/workflows/benchmarks.yml` runs at 22:17 UTC every day, equivalent to 06:17 Asia/Shanghai on the following day, and also supports manual triggering. The workflow uploads results and retains them for 30 days.

To run manually, select **Run workflow** in the GitHub Actions Benchmarks workflow. Scheduled jobs are intended for trend observation; small fluctuations on shared runners should not be treated as strict performance-regression conclusions.

## Extending benchmarks

Implementation code is located in `src/alphamind/benchmarks/runner.py`:

1. Write a workload factory that returns a callable.
2. Register its name in `WORKLOADS`.
3. Keep input construction outside the timed region.
4. Generate inputs with a fixed random seed.
5. Add result and boundary tests under `tests/benchmarks/`.

File-I/O benchmarks use temporary directories. Every operation writes and reads actual Parquet files; network database latency is not mixed into this microbenchmark.

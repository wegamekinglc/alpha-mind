# Benchmarks and Scheduled Jobs

The benchmark command provides reproducible microbenchmarks covering preprocessing, ranked and percentage portfolios, full-history turnover, calc-flow, Parquet I/O, and bar backtesting. It prints a summary to the terminal and writes JSON and Markdown reports.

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

Available `--case` values are `winsorize`, `winsorize_grouped_interp`, `winsorize_grouped_interp_shuffled`, `winsorize_grouped_interp_sparse`, `standardize`, `neutralize`, `rank_build`, `percent_build`, `calc_flow`, `calc_flow_shift`, `turnover`, `parquet`, `backtest_daily`, and `backtest_intraday`.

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

# Research validation and strategy comparisons

For changes to existing callers, see [Migrating research and backtest code](research-migration.md).

## Reproduce the offline study

Run from the repository root. Give each run a new directory.

```bash
uv run --frozen python examples/parquet_demo/research.py --output /tmp/alpha-mind-study
```

The [script](../examples/parquet_demo/research.py) uses the Parquet generator
with 60 fixed synthetic securities and 72 decision dates after warmup. It
tests the mechanics of adding momentum to a value model. The synthetic
signals and returns provide no evidence of market predictability.

- Each date uses cross-sectional ranks of synthetic inputs, winsorization,
  standardization, and residualization against industry indicators and size.
  The example uses signals from the close and measures the next
  close-to-close return. These prices are marks for a research comparison.
  Actual trading requires a feasible signal cutoff, fill model and
  publication history.
- Development uses the first 56 dates, an initial 32-date history and
  three 8-date test blocks. Models include value alone, value plus momentum,
  a random forest, a fixed score and a seeded noise control.
- A one-date gap keeps the last development return strictly before the first
  holdout decision. The final 15 dates use one refit per model and no
  intra-holdout updates. Once inspected, a holdout cannot provide fresh
  evidence for subsequent changes.
- Each phase has its own `trials.parquet` and trial directories. Each trial
  retains its [four evaluation tables](machine-learning.md#walk-forward-validation).
  Use the phase and trial ID together. The top-level registry summarizes
  successful runs. Individual trial records survive fitting failures.
- Under each model, `paired.parquet` compares daily IC with the baseline.
  `interval.parquet` records a four-date block bootstrap interval for the
  mean Rank IC difference. `checks.parquet` records solver status, maximum industry deviation and the
  equal-industry mean of top-minus-bottom quintile simple returns. The
  `rank/` book equally weights the top 12. The `constrained/` book maximizes
  the same score with one third in each industry and a 1/12 position limit.
  Both start from cash and pay 10 bps per unit of full snapshot turnover.
  Check `status` (`optimal` or `optimal_inaccurate`) and the realized
  deviations before using the constrained weights.
- Development also contains `importance.parquet`, `cpcv/` paths,
  `selection.parquet` and `splits.parquet` for PBO, `sensitivity.parquet`
  for two assumed search sizes, `allocation/` and `meta/`. In
  `stress.parquet` all four scenarios start from cash on the second test
  date. They compare original scores, doubled fees, one-session delayed
  scores and exclusion of the Auto industry. In `cpcv/`, `performance.parquet`
  uses snapshot turnover. A second replay writes `drifted.parquet` for the
  same five paths with [drifted turnover](#turnover-after-market-moves)
  and a [publication check](#check-return-publication-times).

Only the CPCV input includes explicit times. Features arrive at the
synthetic close (07:00 UTC) and the decision follows at 07:01 UTC.
The label is `dx` itself, available at 07:00 UTC on `label_end_date`,
the next trading day. The study saves these times in
`development/cpcv/predictions.parquet`. Walk-forward fits keep their
[date-only training cutoff](machine-learning.md#walk-forward-validation).

```python
from pathlib import Path

import alphamind.api as am

root = Path("/tmp/alpha-mind-study/development")
books = {
    name: am.read_parquet(root / name / "rank" / "performance.parquet")
    for name in ["baseline", "linear", "fixed", "forest", "noise"]
}
summary = am.compare_returns(books)
diagnostic = am.probability_of_backtest_overfitting(books, n_blocks=4)
assert diagnostic["splits"].num_rows == 6
```

## Sample weights and validation paths

Use [walk-forward validation](machine-learning.md#walk-forward-validation)
for chronological inference. All runners accept a unique `trial_id`, a
`target` column (default `dx`), `output_dir`, `hypothesis`, `data_version`,
`code_version` and a JSON-serializable `metadata` mapping. Record the
universe version, feature formulas, cost assumptions, seeds and holdout
access policy before comparing model results.

`sample_uniqueness(events, observations=grid)` uses the closed interval
`[label_start, label_end_date]` separately for each code. The grid contains
unique `trade_date, code` bars and must cover both endpoints. Without a grid,
the function uses the union of decision dates and endpoints for each code.
Provide the actual observation grid for sparse events. Output rows follow
input order. `uniqueness` averages the reciprocal number of overlapping
events across each event's bars. `sample_weight` rescales this to mean one.
`sequential_bootstrap(events, observations=grid, seed=7, draws=100)`
samples with replacement, updating marginal uniqueness after each draw.
It returns `draw`, original `row_index` and keys. Draw only from a training
partition. The bootstrap recomputes all candidate scores for every draw.

For trainable models, `sample_weight="uniqueness"` computes weights separately
inside each fit and early-stopping partition. Supply `observations` for a
custom grid. Other strings identify precomputed weight columns.
`effective_samples` reports the squared sum of fit weights divided by the
sum of squared weights. It measures weight concentration and does not
estimate the number of independent observations. Each fold also records
minimum and maximum weights and the largest fraction of weight assigned
to one date. The runner clones scikit-learn estimators from their parameters
so an existing warm-start fit cannot carry trees into a fold.

```python
from datetime import timedelta

import pyarrow.compute as pc

panel = am.read_parquet(root.parent / "panel.parquet").slice(0, 56 * 60)
close = timedelta(hours=7)
features_at = pc.add(panel["trade_date"], close)
panel = panel.append_column("feature_available_at", features_at)
panel = panel.append_column("decision_at", pc.add(features_at, timedelta(minutes=1)))
panel = panel.append_column("label_available_at", pc.add(panel["label_end_date"], close))
model = am.LinearRegression(features=["value", "momentum"])
run = am.run_cpcv(panel, model, trial_id="paths", n_groups=6, test_groups=2, embargo=1)
options = dict(top_n=12, transaction_cost_bps=10)
paths = am.replay_predictions(run["predictions"], **options)
drifted = am.replay_predictions(
    run["predictions"],
    turnover_basis="drifted",
    return_available_at_col="label_available_at",
    **options,
)
assert paths["positions"].equals(drifted["positions"])
assert drifted["performance"].num_rows == 5 * 56
assert not paths["performance"]["turn_over"].equals(drifted["performance"]["turn_over"])
```

`combinatorial_purged_splits` holds out combinations of consecutive date
groups. It removes training labels that overlap any test label, then
embargoes the requested number of observed decision dates following the
last realization in each contiguous test segment. All intervals must be
complete. `run_cpcv` assigns successive appearances of each group to
successive paths in combination order. The fold record pairs `test_groups`
with `path_ids`. Six groups with two held out give 15 fits and five full
paths. Each path scores each date and code once. Paths share fitted models,
can include future training dates and are dependent. Use them as research
scenarios. Combinations grow rapidly with the group count.

`compare_predictions(baseline, candidate)` checks keys, target and shared
return windows and scores the same finite pairs on both sides. Deltas are
candidate minus baseline. `block_mean_interval(daily, column="rank_ic_delta", block_size=4, seed=7)`
resamples circular blocks of sorted observed dates for a percentile interval
on the mean. Defaults are 1,000 draws and 95% confidence. Supply one finite
metric per date and check calendar gaps before use. Short histories give
imprecise intervals. `out_of_sample_importance` accepts the forward
split settings, a required `seed`, optional named feature `groups` and
additional permutation `strata` such as industry. Within each test date
and stratum it shuffles all members of a group together. Set `repeats` to
average multiple permutations and inspect `permutation_std` for dispersion.
The default runs one permutation. Each fold records
baseline MSE, the MSE increase after permutation or refitting without the
group, and the MSE from training on that group alone. Dropping every feature
has no score. Keep transformations causal and use only known strata.

## Portfolio accounting

`portfolio_report(positions, returns)` accounts for one path. Supply finite
target `weight` values and security log returns `dx`, each keyed uniquely by
`(trade_date, code)`. Inputs can be unsorted. Omit `returns` if positions
already contain the returns and any labels. Give a `schedule` with one
`period_end` per `trade_date` covering exactly the decisions, or supply
`label_end_date` with the returns. The end must follow the decision.
Use Arrow dates or UTC timestamps for the schedule. Plain date strings
in `period_end` fail conversion to UTC microseconds.
Every held name needs a finite return and any supplied end must match the
period. Represent a cash date with zero weights and a valid period end.
For an all-cash portfolio without risk attribution, keep the `dx`
column even if every value is null. Both turnover modes preserve an inferred
Arrow `null` type in `positions` and report zero contributions and NAV of one.

Use consistent key types across holdings, returns and risk exposures.
For floating-point codes, both turnover modes match by exact numeric value.
For example, `-0.0` and `0.0` identify one security, so supplying both on
the same date in one table creates a duplicate key. When matching `float32`
and `float64` codes, the report widens the `float32` values for comparison.
Even a small difference after conversion prevents a match. The
`positions` and `security` outputs keep the holdings' floating-point code type.

The result is a dictionary of Arrow tables.

- `positions` contains the keys, `weight`, `dx`, any return labels
  (`label_start`, `label_end_date`) and `contribution`, sorted by date and
  code. Contribution is `weight * expm1(dx)`. A zero weight contributes
  zero even with a missing return.
- `performance` contains the schedule in date order, then `gross_return`
  (summed contributions), `turn_over`, `transaction_cost`, `net_return`,
  `log_return`, `nav` and `leverage` (sum of absolute targets). The net
  simple return is gross less costs. NAV compounds from one. The decision
  date keeps its [normalized type](arrow-data.md#type-normalization).
  Window endpoints use UTC microseconds and metrics use `float64`.
- Supply `risk_table` with unique keys and numeric loadings to add
  `security`, `exposures`, `factor_returns` and daily `attribution`. Include
  zero weights for the full regression universe. All regression rows need
  finite returns, exposures and matching windows. Exposure uses target
  weights. Factor contributions, residual and negative fees sum to net return.

### Turnover after market moves

Both `portfolio_report` and `replay_predictions` count buys and sells.
They start in cash, match securities by code, treat absent names as zero
and leave final holdings open. The keyword `turnover_basis` determines
which weights to subtract from the new targets before summing absolute
changes.

| Basis | Weights before rebalancing | Timing requirements |
| --- | --- | --- |
| `"snapshot"` (default) | Previous targets | A period can end before or on the next decision date. For delayed execution, use explicit observation windows as described below. |
| `"drifted"` | For each prior holding, `weight * exp(dx) / (1 + net_return)` using the previous period's values | Each `period_end` must equal the next decision date, if any. A schedule with `period_start` is invalid. |

For delayed snapshot trades, include `period_start` in the schedule for
`portfolio_report`. It marks the first return observation after each
decision and must be no later than `period_end`. These closed windows
must be disjoint. Supplied `label_start` values on held and regression
rows must match the scheduled starts.

Use drifted turnover only with complete holding-period returns available
before the next rebalance. The optional `label_start` marks the first
return observation. In drifted mode it must agree
across held and regression rows for the date and fall in
`(trade_date, period_end]`. A one-observation window can start and end on
the same day.

`transaction_cost_bps` defaults to zero and must be finite and nonnegative.
The fee fraction is `turn_over * transaction_cost_bps / 10_000`. Drifted
accounting sizes targets using pre-fee NAV and deducts fees once from cash.
Cash can be negative, earns no interest and contributes no turnover.
Both modes require finite, positive NAV at period end. Drifted accounting
also rejects fees that consume the entire opening NAV or more, even if
subsequent gains would cover them. See the
[two-security example](performance-attribution.md#rebalancing-to-unchanged-weights).

### Check return publication times

With `turnover_basis="drifted"`, set `return_available_at_col` to the
name of the column recording when each `dx` became available. The default
(`None`) skips the check and requires no timestamps. A blank name or a
column name with snapshot turnover raises `ValueError`. Reuse
`label_available_at` only when the model label and `dx` become available
together. Otherwise supply a separate return timestamp.

| Function | Where to supply the times | Which rows set the daily cutoff |
| --- | --- | --- |
| `portfolio_report` | Put `decision_at` in `positions` and the publication column alongside `dx` in `returns`, or both in `positions` when omitting `returns`. | All positions on the date, including zero weights. Keep those rows if they can move the cutoff earlier. |
| `replay_predictions` | Include both columns in `predictions`. | All predictions for that trial and path across folds, including unselected rows and null or nonfinite scores. |

For a direct report, `positions` and `returns` must each describe a single
path. Each `trial_id` or `path_id` column present must have one valid value
throughout its table. Shared identifiers must match before joining by
`(trade_date, code)`. A common returns table can omit both identifiers.

Each time column must appear exactly once and have a timezone-aware
Arrow timestamp type, even if all releases are null. Every `decision_at`
must be present and fall on its `trade_date` in UTC. For every nonzero
holding with a following decision, the release must fall in this interval.
This includes shorts and names sold at the next decision.

```text
period_end <= return publication time < earliest decision_at on the next date
```

For example, if the period ends on January 6 at midnight UTC and the
earliest decision is 09:30 UTC+08, a release at 08:00 or 09:29 local
time passes. A 09:30 release fails. An unselected prediction at 09:28
would also rule out the 09:29 release. The report raises `ValueError`
without substituting another security.

All decisions and checked publication values must be non-null and convert
losslessly to UTC microseconds. Only the publication values may be null
or have sub-microsecond precision on zero-weight rows, unselected
predictions and the last date of each path.
The usual return and risk attribution requirements still apply. The check
adds no columns to either output table.

#### Preserve identifier precision

With the publication check enabled, both functions preserve Arrow decimal
`code`, `trial_id` and `path_id` values. Use the same key types, including
decimal precision and scale, across positions, returns and risk exposures.
For example, codes `2**53` and `2**53 + 1` identify different securities.
A return for one cannot settle the other. Switching the entire portfolio
between them at flat prices and zero fees gives turnover `[1, 2]`.

Pass the original Arrow inputs directly. Without the check, plain decimal
keys follow the usual [conversion to float64](arrow-data.md#type-normalization),
which can collapse these two codes into one. Alpha-Mind's file helpers and
`as_arrow` also perform that conversion. If you use those helpers, store
precise identifiers as strings before writing. The report cannot recover
digits already lost.

The check converts plain `binary`, `large_binary` and `large_string`
identifiers to UTF-8 `string`. Empty identifiers, including `b""`, raise
`ValueError`. Dictionary keys compare by decoded value. Both functions
restore the input dictionary type for `positions.code`. `replay_predictions`
also restores dictionary types for `trial_id` and `path_id` in both
`positions` and `performance`.

With `risk_table` and the publication check enabled, `portfolio_report`
restores the dictionary type in `security.code` only for decimal and
floating-point codes. For example, dictionary-encoded string codes keep
their dictionary type in `positions.code` and appear as plain `string`
in `security.code`.

### Replay predictions across folds

`replay_predictions(predictions, top_n=12)` takes `trade_date`, `code`,
`prediction`, `dx` and `label_end_date`. Within each path, every date and
code pair must be unique even across folds. Set `top_n` to a positive
integer. Each date needs at least that many finite scores. The function
selects the top names by descending score and ascending code, then
weights them equally before checking realized returns.

Each distinct combination of the available `trial_id` and `path_id`
columns starts in cash at NAV one. With neither column there is one path.
Holdings, cash and NAV carry across `fold_id` boundaries within a path.
Use non-null identifiers. Drifted mode also rejects NaN and empty strings
in codes and path keys. Zero is a valid path ID. Both modes treat `-0.0`
and `0.0` as the same code, trial ID or path ID across folds. Both result
tables retain the path keys and sort by those keys, then by date. Within a date,
`positions` sorts by code.

### Adapt existing performance tables

`return_report` accepts existing performance tables. Use `source="rank"`
with a period end on each row. If the ranked backtest supplied both
`gross_return` and `transaction_cost`, keep those columns. The adapter
checks that their difference in simple units agrees with the reported net
return. It rejects an additional fee, including when the backtest used
an explicit zero rate. For `source="strategy"`, pass an explicit
realized `schedule`. The adapter drops the initial placeholder, aligns
shifted returns to decisions and converts portfolio and benchmark log
returns to simple returns. Pass the optional strategy `diagnostics` table
to attach solver, exit turnover and constraint diagnostics after verifying
decision dates and realized turnover. Excess equals net return less gross leverage
times benchmark return. `source="intraday"` needs only `timestamp`, `return`
and `nav`. It preserves bars and existing fees, verifies compounding and
rejects an additional cost. To compare with a daily strategy, pass the
original replay, its fills and a calendar to
[`intraday_period_report`](strategy-backtesting.md#intraday-period-reports).

## Event and secondary targets

`triple_barrier_labels(prices, events, horizon=5, take_profit=0.04, stop_loss=0.02)`
enters at the event close and scans up to five subsequent observations for
that code. Prices and events require unique daily keys. Use positive finite
prices. With a positive event `volatility` column the two distances are
multiples of volatility. Otherwise they are simple return fractions.

The default `mode="close"` checks and fills at closes. `mode="ohlc"` checks
the opening price first, fills gaps at the open, and assumes fills at the
barrier for intrabar touches. A double touch with unknown ordering is
`ambiguous`. The vertical exit uses the final close. Missing future bars at
the tail produce `censored` events unless a barrier was already reached.
Both unresolved cases have null returns and targets. Missing sessions
inside a price series cannot be inferred from observed bars.

Outputs include entry and exit prices, touch type, actual window, underlying
market log return `dx` and signed simple `net_return` after one round-trip
`transaction_cost_bps` charge. Without a side, `target` is the sign of net
return. An explicit `side` of +1 or -1 produces a binary profitability
target. Event labels with different exits require a separate execution
simulation for portfolio accounting.

`meta_labels(run, threshold=0, transaction_cost_bps=20)` checks a completed
walk-forward run against its fold records and uses the sign of
`prediction - threshold` as the side. Exact ties have no target. Use 0.5
for probability scores if appropriate. For event-based exits, pass the
result's keys and nonzero sides to `triple_barrier_labels` with fresh price
paths. Keep primary scores out of sample and apply fees once per label.
The example filters signals with secondary probabilities above 0.5 and
leaves rejected budgets in cash. Portfolio fees are calculated separately
from actual trades. Recheck constraints after filtering or sizing.

Binary classifiers implement `predict_probability(x, positive_class=1)`.
With `positive_class` the runners emit that class's probability and a binary
indicator target, adding daily Brier score and clipped log loss to coverage
and IC. Native XGBoost requires `binary:logistic`. Optional
`calibration_dates` reserves a separate final block of eligible training
dates, purges immature labels from the preceding fit and fits a logistic
calibrator on clipped probability logits. This block must contain both
classes. Unexpected calibration or test classes raise an error. Early
stopping, when used, stays inside the preceding fit period.

## Search diagnostics and allocation

Give `compare_returns` at least two named performance tables covering the
same non-overlapping windows. Use at least three periods with finite simple
`net_return` above −1 and positive variance for each strategy. Keep sampling
frequencies consistent. Sharpe ratios use sample standard deviation, zero reference
return and no annualization. `compare_returns` reports total return,
volatility, drawdown from an initial NAV of one, longest underwater run,
concentration of absolute returns, optional turnover and summed costs.

`probabilistic_sharpe_ratio` uses sample length, skewness and Pearson
kurtosis against a same-frequency benchmark. `deflated_sharpe_ratio`
uses the sample dispersion of trial Sharpes and an explicit effective
independent search count. `compare_returns` leaves the hurdle and DSR null
unless `effective_trials` is given. Use a documented sensitivity range
between two and the number of recorded trials. Serial dependence and
incomplete search records limit interpretation. See Bailey and López de
Prado's [Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).

`probability_of_backtest_overfitting` enumerates half-block combinations
of an even number of contiguous blocks. Extra periods go to earlier blocks.
The highest in-sample Sharpe wins, with alphabetical tie breaking. Test
ranks use average ties divided by the candidate count plus one. The result
contains the fraction with nonpositive logit (`pbo`) and the `splits` table.
Undefined Sharpe ratios raise an error. See [The Probability of Backtest
Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf).

`hierarchical_risk_parity` estimates static weights from the supplied
window. It uses single-linkage correlation distances, tree order and
recursive bisection with inverse-variance cluster estimates.
`rolling_allocations(reports, lookback=20)` compares HRP, equal weight,
inverse variance and the long-only minimum-variance builder with a fresh
covariance per window. By default only periods ending strictly before a
decision qualify. Set `include_same_day=True` only for known same-day
realizations. Additional allocation fees apply on top of underlying net
returns. The positions table includes the estimation cutoff, solver status
and normalized contributions to variance, null at zero portfolio variance.
Weights have no stock-level industry or tracking-risk constraints.

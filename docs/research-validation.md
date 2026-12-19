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
  The example assumes observable signals at the decision close and measures
  the next close-to-close return. Actual trading requires a feasible signal
  cutoff, fill model and publication history.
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
  Both start from cash and pay 10 bps per unit of full turnover.
- Development also contains `importance.parquet`, `cpcv/` paths,
  `selection.parquet` and `splits.parquet` for PBO, `sensitivity.parquet`
  for two assumed search sizes, `allocation/` and `meta/`. In
  `stress.parquet` all four scenarios start from cash on the second test
  date. They compare original scores, doubled fees, one-session delayed
  scores and exclusion of the Auto industry.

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
panel = am.read_parquet(root.parent / "panel.parquet").slice(0, 56 * 60)
model = am.LinearRegression(features=["value", "momentum"])
run = am.run_cpcv(panel, model, trial_id="paths", n_groups=6, test_groups=2, embargo=1)
paths = am.replay_predictions(run["predictions"], top_n=12, transaction_cost_bps=10)
assert paths["performance"].num_rows == 5 * 56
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

`portfolio_report(positions, returns, transaction_cost_bps=10)` takes
executed snapshots keyed by `trade_date, code` with `weight` and a return
table with log return `dx`. Omit `returns` if positions already contain it.
Specify a `schedule` with `trade_date, period_end` or supply
`label_end_date`. Every held name must have a finite return and the same end
as its ledger period. With delayed execution, supply `period_start` for the
first included return observation after each decision. This checks closed
realization windows against one another and validates supplied security
`label_start` values. Without it, the preceding period must end by the next
decision. Compounding overlapping windows raises an error.

- The `positions` result includes each security's simple return contribution
  `weight * expm1(dx)`. The `performance` result records the gross sum,
  gross leverage, full L1 turnover from the previous snapshot, fees,
  simple net return, log net return and compounded NAV starting at one.
  Fees equal turnover times basis points divided by 10,000. Opening trades
  count. There is no implicit terminal liquidation or drift adjustment.
- Supply `risk_table` with both keys and numeric factor loadings to add
  `security`, `factor_returns`, `exposures` and daily `attribution`.
  Include zero-weight rows for the full regression universe. Every
  regression row needs a return and exposures. Factor contributions,
  residual and negative fees must reconcile to net return.
- `replay_predictions` ranks finite scores descending, breaking ties by
  ascending code. Each date must contain at least `top_n` finite scores.
  It assigns equal weights before inspecting realized
  returns and carries positions across fold boundaries within each trial
  and path. It returns positions and performance.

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
times benchmark return. `source="intraday"` preserves bar timestamps,
existing fees and NAV, verifies compounding and rejects an additional cost.
Aggregate bar returns to comparable windows before cross-strategy analysis.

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

Use named performance tables sharing the same non-overlapping decision and
realization dates with finite simple `net_return`. Keep sampling frequencies
consistent. Sharpe ratios use sample standard deviation, zero reference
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

# Migrating research and backtest code

Use this checklist when rerunning a saved factor study or replacing a local
evaluation loop. The [research guide](research-validation.md) covers the new
experiments and their assumptions. The [API reference](api-reference.md)
lists the public entry points.

## Rebuild the panel

| Boundary | What changed | Migration check |
| --- | --- | --- |
| [Factor queries](factor-expressions.md) | Cross-sectional inputs use membership on each historical date. A raw lag can still use pre-entry history. | Compare a one-day query with the same day in a range using identical lookback data. Keep group keys with the panel when sorting. |
| [Feature versions](arrow-data.md#choose-the-cutoff-before-ranking) | `join_point_in_time` still uses individual decision times by default. | Before a market-wide rank, pass `cutoff_by=["trade_date"]`. Keep `cutoff_at` and `available_at` for audit and project them out before calling `Transformer`. |
| [Preprocessing](data-preprocessing.md) | Centered risk columns participate in neutralization even if their sum is zero. | Recompute residuals and compare exposures. All-zero columns are still skipped. |
| [Training and prediction](machine-learning.md) | Features, labels and risk rows align by unique date and code. Prediction buckets can retain candidates with unavailable labels. | Keep the Arrow keys through every join. Use `prepare_data(..., include_unlabeled=True)` to opt in outside `fetch_data_package`. Mask nonfinite labels only when fitting or scoring. |
| [SQL return windows](databases.md#forward-return-window-end-dates) | The range query can return both observed endpoints. | Request `include_label_window=True` for absolute security returns. Retain `label_start` and `label_end_date` across suspensions. |

The default SQL training cutoff remains unchanged. Use
`label_cutoff="prior_session"` for completed forward labels where supported.
For a daily Arrow panel use `run_walk_forward` with explicit label ends.
Only use same-day publication timestamps when the data source documents
availability at that time. Check `folds` for exclusions, training ranges,
validation and calibration dates. Keep the final holdout separate from
parameter selection.

## Change the fitting loop

- Supply a model template with explicit feature names. Each fold clones the
  estimator parameters, including a configured seed. Existing warm-start
  trees cannot pass into the next fit.
- Use a column name for supplied weights or `sample_weight="uniqueness"` for
  weights recomputed per training and early-stopping subset. Supply a bar grid
  for sparse events. `effective_samples` and `max_date_weight_share` help
  identify concentrated training weights.
- With dated inputs, native `XGBTrainer.eval_sample` reserves complete final
  dates. To provide your own validation set, omit `eval_sample` and pass
  `eval_set=(valid_x, valid_y)`. Undated automatic splits warn and fall back
  to trailing rows. Save `best_iteration` and `prediction_rounds` with results.
- Keep predictions keyed by trial, fold, date and code. CPCV adds `path_id`.
  Replaying each fold from cash inflates turnover. Pass all folds of a path
  together to `replay_predictions`. Use only forward runs for `meta_labels`.

## Enforce a trading mask

Existing rank calls keep `strict_eligibility=False`. To exclude suspended
securities, mark them `False` in the trading mask and enable
`strict_eligibility=True`. Check that enough finite, tradable scores
remain to fill each quota.
[Rank and percentage builders](portfolio-construction.md#strict-eligibility)
apply `masks` to whole rows and exclude missing scores per signal.
[Ranked analysis](factor-analysis.md#strict-ranked-selection) uses
`is_tradable` across the date and divides the full benchmark budget
among the winners. Keep benchmark weights even for excluded securities.
Missing benchmark weights and unfillable quotas raise `ValueError`.

## Reconcile realized returns

A security's `dx` is a log return. Convert to simple returns before weighting.
A portfolio with equal weights and security gains of 20% and −10% earns 5%
before fees. The initial purchase has turnover one. At 10 basis points the
net return is 4.9%. The following two accounting paths should agree.

```python
from datetime import date
from math import isclose, log1p

import pyarrow as pa

from alphamind.api import portfolio_report, return_report, run_rank_backtest

start, end = date(2026, 1, 5), date(2026, 1, 6)
panel = pa.table(
    {
        "trade_date": [start, start],
        "code": ["B", "A"],
        "score": [1.0, 2.0],
        "dx": [log1p(-0.10), log1p(0.20)],
    }
)
schedule = pa.table({"trade_date": [start], "period_end": [end]})
realized, positions = run_rank_backtest(panel, schedule, top_n=2, transaction_cost_bps=10)
ledger = return_report(realized, source="rank")
rebuilt = portfolio_report(positions, panel, schedule=schedule, transaction_cost_bps=10)
for result in (ledger, rebuilt["performance"]):
    assert isclose(result["gross_return"][0].as_py(), 0.05)
    assert isclose(result["transaction_cost"][0].as_py(), 0.001)
    assert isclose(result["nav"][0].as_py(), 1.049)
```

| Existing output | Input to `return_report` | Fee handling |
| --- | --- | --- |
| Ranked backtest without a rate | `source="rank"` | Optionally supply `transaction_cost_bps` to compute the cost from full L1 turnover. |
| Ranked backtest with a rate, including explicit zero | `source="rank"` | Pass both `gross_return` and `transaction_cost` through unchanged. The adapter verifies the reported net log return and converts returns to simple units. |
| [SQL strategy](strategy-backtesting.md) | `source="strategy"`, a realized `schedule` and optional `diagnostics` | The adapter drops the placeholder row and aligns returns to decisions. Supply `period_start` when execution is delayed. |
| [Intraday backtest](performance-attribution.md) | `source="intraday"` | Fees are already included. Preserve the timestamp and NAV. Reconcile individual trades using the optional fills table. |

`portfolio_report` and `replay_predictions` default to
`turnover_basis="snapshot"`, matching the target changes used by the
ranked backtest and CLI. To reprice the same selections after market
moves, run [drifted accounting](research-validation.md#turnover-after-market-moves)
on the weights and security returns. Use contiguous periods without
`period_start` and pass the fee rate once. Existing net portfolio returns
alone cannot recover the trades.

Older files need no new columns. To [check publication times](research-validation.md#check-return-publication-times)
with drifted turnover, retain `decision_at` for the full cross-section
and name the timezone-aware release column with `return_available_at_col`.
Use `label_available_at` only if it records when `dx` became available.
Window end dates alone cannot establish that a return arrived before the
next decision.

For [intraday period comparisons](strategy-backtesting.md#intraday-period-reports),
keep the original bar performance, request `return_fills=True` and supply
an explicit session mapping. To [verify opening NAV](strategy-backtesting.md#verify-opening-nav),
also retain `performance["leverage"]` and pass the input `bars` and the
replay's second result as `closing_positions`. Omitting both keeps the
original three-table checks.

A delayed execution update carries the leverage of the realized trade.
Custom executors should consume `data_dict["return"]` as a simple return
and tolerate the additional `leverage` key. Missing realization dates defer
feedback until historical decisions are complete. A missing held security
return raises an error identifying the date and code.

## Check downstream attribution

`risk_analysis` still returns two tables by default. The second is now
portfolio exposure, the sum of weights times loadings for each factor.
Older results multiplied the first weight by the fitted factor return.
Rebuild derived reports using `return_factor_returns=True` for a third table
of regression coefficients. Use the full keyed regression universe, including
zero weights. With `portfolio_report`, daily factor contributions, residual
and negative fees must sum to `net_return`. The original Parquet demo keeps
its file names. Regenerate its backtest and attribution files together.

Run the [offline study](../examples/parquet_demo/README.md#separate-research-study)
into a fresh output directory. Check the ledger against the first day's
holdings, a rebalance with exits, and the final realized period. Use the
[research benchmarks](benchmarks.md#research-workloads) to measure the
affected paths under the same environment and input sizes.

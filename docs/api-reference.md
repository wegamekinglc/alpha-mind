# API Reference

This page indexes public functionality; see individual feature documents for detailed parameters and examples. `alphamind.api` provides compatibility exports for selected common functions, while the tables also list more explicit direct-import modules.

## Arrow and files

Module: `alphamind.data.arrow`

| API | Purpose |
| --- | --- |
| `as_arrow(data, schema=None)` | Normalize a Table, RecordBatch, RecordBatchReader, or object exposing `to_pyarrow()` to an Arrow table |
| `as_arrow_array(values)` | Normalize an Arrow array, chunked column, or external sequence to a contiguous Arrow array |
| `last_index_in(values, value_set)` / `align_values(...)` | Find or align code columns by last occurrence, with optional default weights for missing values |
| `read_table(path, file_format=None, columns=None, filters=None, **options)` | Read by extension or explicit format |
| `write_table(table, path, file_format=None, **options)` | Write Parquet, IPC, Feather, or CSV and return the destination `Path` |
| `read_parquet(path, **options)` / `write_parquet(...)` | Parquet-specific entry points |
| `read_sql(query, connection, parameters=None)` | Read Arrow through ConnectorX |
| `from_numpy(values, names)` | Convert a numerical matrix to Arrow |
| `to_numpy(table, columns=None, dtype=None)` | Convert Arrow numerical columns to a two-dimensional matrix |
| `column_values(table, name)` | Convert a single column to NumPy |
| `with_column(table, name, values)` | Append or replace a column |
| `drop_nulls`, `drop_duplicates`, `replace_inf` | Data cleaning |
| `empty_table(names=())` / `timestamp_scalar(value)` | Empty tables and UTC timestamp scalars |

See [Arrow and files](arrow-data.md) for details.

`alphamind.data.join_point_in_time(decisions, versions, *, feature_columns, max_age_days=None, cutoff_by=None)`
returns a `pyarrow.Table` in decision order with the selected features,
`observation_date` and `available_at` appended. Each row uses its own
`decision_at` by default. Pass a sequence of decision columns including
`trade_date` to share each group's earliest instant and append `cutoff_at`.
Both release and cutoff times use UTC nanoseconds. See
[Point-in-time feature alignment](arrow-data.md#point-in-time-feature-alignment).

## Trading calendar

Module: `alphamind.data.calendar`

- `Period`, `BizDayConventions`, `DateGeneration`
- `isBizDay(calendar, ref_date)`
- `bizDatesList(calendar, start_date, end_date)`
- `advanceDateByCalendar(calendar, ref_date, period, convention=...)`
- `makeSchedule(start_date, end_date, frequency, calendar=..., ...)`

See [Trading calendars and rebalancing schedules](calendar.md) for details.

## Factors and preprocessing

| Module | API |
| --- | --- |
| `alphamind.data.transformer` | `Transformer`, `factor_translator` |
| `alphamind.formula` | `Expression`, `LAST`, `SHIFT`, `MA`, `STD`, `SUM`, `MAX`, `MIN`, `EMA`, `MACD` |
| `alphamind.formula.expressions` | `Literal` |
| `alphamind.formula` | `CSRank`, `CSQuantiles`, `CSRes`, `CSTopN`, `CSBottomN` |
| `alphamind.formula` | `encode_formula`, `decode_formula` |
| `alphamind.data.processing` | `factor_processing` |
| `alphamind.data.winsorize` | `winsorize_normal`, `NormalWinsorizer` |
| `alphamind.data.standardize` | `standardize`, `Standardizer`, `projection` |
| `alphamind.data.neutralize` | `neutralize`, `ls_fit`, `ls_res`, `ls_explain` |
| `alphamind.data.rank` | `rank`, `percentile` |
| `alphamind.data.quantile` | `quantile` |

See [Factor expressions](factor-expressions.md) and [Data preprocessing](data-preprocessing.md) for details.

## Databases and universes

| Module | API |
| --- | --- |
| `alphamind.data.engines.sqlengine.mysql` | MySQL `SqlEngine` |
| `alphamind.data.engines.sqlengine.postgres` | PostgreSQL `SqlEngine` |
| `alphamind.data.engines.sqlengine.clickhouse` | ClickHouse `SqlEngine(dsn)` for intraday replay inputs, enabled by the `clickhouse` extra |
| `alphamind.data.engines.sqlengine.repository` | `ArrowSQLRepository` |
| `alphamind.data.dbmodel.models.mysql` | MySQL ORM models including `IntradayBar`, `IntradayTarget`, and `Base` |
| `alphamind.data.dbmodel.models.postgres` | PostgreSQL ORM models including `IntradayBar`, `IntradayTarget`, and `Base` |
| `alphamind.data.engines.universe` | `Universe`, `OrUniverse`, `AndUniverse`, `XorUniverse`, `load_universe` |
| `alphamind.data.engines.utilities` | `industry_list` |
| `alphamind.data.engines.sqlengine.constants` | `risk_styles`, `industry_styles`, `macro_styles`, `total_risk_factors` |

The MySQL and PostgreSQL `SqlEngine` query families include `fetch_codes*`, `fetch_factor*`, `fetch_dx_return*`, `fetch_industry*`, `fetch_risk_model*`, `fetch_benchmark*`, `fetch_trade_status*`, and `fetch_data*`.

The MySQL, PostgreSQL, and ClickHouse engines provide `create_intraday_tables`, `write_intraday_bars`, `write_intraday_targets`, `fetch_intraday_bars`, `fetch_intraday_targets`, and `fetch_intraday_data`. See [Intraday bar and target storage](databases.md#intraday-bar-and-target-storage).

`fetch_dx_return(..., include_label_end_date=True)` and
`fetch_dx_return_range(..., include_label_end_date=True)` add the actual
window end date for each absolute forward return. See
[Forward return window end dates](databases.md#forward-return-window-end-dates).
The range query also accepts `include_label_window=True` for both endpoints.

`ArrowSQLRepository` provides `create_all`, `read`, and `write`. See [Databases](databases.md) and [Universes](universes.md) for details.

## Factor and performance analysis

| Module | API |
| --- | --- |
| `alphamind.analysis.quantileanalysis` | `quantile_analysis`, `er_quantile_analysis` |
| `alphamind.analysis.factoranalysis` | `factor_analysis`, `er_portfolio_analysis` |
| `alphamind.analysis.crosssetctions` | `cross_section_analysis`, `cs_impl` |
| `alphamind.analysis.calculators` | `calculate_turn_over(pos_table)` returns [daily turnover for each weight column](performance-attribution.md#turnover) |
| `alphamind.analysis.riskanalysis` | `risk_analysis` with optional `return_factor_returns=True` |
| `alphamind.analysis.reporting` | `return_report`, `portfolio_report`, `replay_predictions`, `intraday_period_report` |
| `alphamind.analysis.experiments` | `compare_predictions`, `block_mean_interval`, `out_of_sample_importance` |
| `alphamind.analysis.selection` | `compare_returns`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `probability_of_backtest_overfitting` |
| `alphamind.analysis.perfanalysis` | `perf_attribution_by_pos`, `aggregate_attribution` |
| `alphamind.settlement.simplesettle` | `simple_settle` |

Note that `crosssetctions` is a historical spelling in the current source. See [Factor analysis](factor-analysis.md) and [Performance attribution](performance-attribution.md) for details.

### Ranked analysis

Both functions are available from `alphamind.api` and return a pair of
Arrow tables, with `None` in place of settlement when `detail_analysis=False`.

```text
factor_analysis(factors, factor_weights, industry, d1returns=None, detail_analysis=True,
                benchmark=None, risk_exp=None, is_tradable=None, constraints=None,
                method="risk_neutral", *, strict_eligibility=False, **kwargs)
er_portfolio_analysis(er, industry, dx_return, constraints=None, detail_analysis=True,
                      benchmark=None, is_tradable=None, method="risk_neutral", *,
                      strict_eligibility=False, **kwargs)
```

With `method="rank"`, set `strict_eligibility=True` to require `use_rank`
finite, tradable scores across the [whole cross-section](factor-analysis.md#strict-ranked-selection).

### Reporting

These functions are also exported from `alphamind.api`.

| Signature | Arrow result |
| --- | --- |
| `portfolio_report(positions, returns=None, *, transaction_cost_bps=0.0, schedule=None, risk_table=None, turnover_basis="snapshot", return_available_at_col=None)` | Dictionary of `performance` and `positions` tables for one path, plus four [attribution tables](research-validation.md#portfolio-accounting) with `risk_table` |
| `replay_predictions(predictions, *, top_n, transaction_cost_bps=0.0, turnover_basis="snapshot", return_available_at_col=None)` | Dictionary of `performance` and `positions` tables for [equal-weight selections by trial and path](research-validation.md#replay-predictions-across-folds) |
| `return_report(performance, *, source, transaction_cost_bps=0.0, schedule=None, diagnostics=None)` | [Performance table](research-validation.md#adapt-existing-performance-tables) for `"rank"`, `"strategy"` or `"intraday"` (one row per bar) |
| `intraday_period_report(performance, fills, periods, *, bars=None, closing_positions=None)` | [One row per mapped period](strategy-backtesting.md#intraday-period-reports) with net returns, NAV, turnover and fees |

`"snapshot"` compares consecutive targets. Set `turnover_basis="drifted"`
to [rebalance from realized holdings](research-validation.md#turnover-after-market-moves)
over contiguous periods. Only this mode accepts a column name in
`return_available_at_col` to [check return publication times](research-validation.md#check-return-publication-times).
For intraday reports, pass `bars` and `closing_positions` together to
[verify opening NAV and execution prices](strategy-backtesting.md#verify-opening-nav).

## Risk and portfolios

| Module | API |
| --- | --- |
| `alphamind.portfolio.riskmodel` | `RiskModel`, `FullRiskModel`, `FactorRiskModel` |
| `alphamind.portfolio.rankbuilder` | `rank_build(er, use_rank, groups=None, masks=None, *, strict_eligibility=False)` |
| `alphamind.portfolio.percentbuilder` | `percent_build(er, percent, groups=None, masks=None, *, strict_eligibility=False)` |
| `alphamind.portfolio.longshortbulder` | `long_short_builder` |
| `alphamind.portfolio.linearbuilder` | `linear_builder` |
| `alphamind.portfolio.meanvariancebuilder` | `mean_variance_builder`, `target_vol_builder` |
| `alphamind.portfolio.optimizers` | `LPOptimizer`, `L1LPOptimizer`, `QuadraticOptimizer`, `TargetVolOptimizer` |
| `alphamind.portfolio.constraints` | `BoundaryDirection`, `BoundaryType`, `BoundaryImpl`, `BoxBoundary`, `LinearConstraints`, `create_box_bounds`; legacy `Constraints` |
| `alphamind.portfolio.hrp` | `hierarchical_risk_parity`, `rolling_allocations` |
| `alphamind.portfolio.evolver` | `evolve_positions` |

Import the [rank and percentage builders](portfolio-construction.md#ranked-and-percentage-portfolios)
from their modules. They return NumPy selection indicators for each group and signal.

`longshortbulder` is also a historical spelling in the current source. All numerical optimizer classes default to reusable DPP models with Clarabel; call `solve(...)` to update parameters on a cached instance. See [Risk models](risk-models.md) and [Portfolio construction](portfolio-construction.md) for details.

## Execution

| Module | API |
| --- | --- |
| `alphamind.execution.baseexecutor` | `ExecutorBase` defines the execution interface and computes turnover |
| `alphamind.execution.naiveexecutor` | `NaiveExecutor` accepts complete targets |
| `alphamind.execution.thresholdexecutor` | `ThresholdExecutor` applies an absolute or relative turnover threshold |
| `alphamind.execution.targetvolexecutor` | `TargetVolExecutor` scales weights using a historical return window |
| `alphamind.execution.pipeline` | `ExecutionPipeline` chains executors and synchronizes holdings |

`ExecutorBase` provides `execute`, `set_current`, `update` and `calc_turn_over`.
The three concrete executors and the pipeline are also available from
`alphamind.api`. See [Executors](execution.md) for target schemas and state updates.

## Models

| Module | API |
| --- | --- |
| `alphamind.model` | `ConstLinearModel`, `LinearRegression`, `LassoRegression`, `LogisticRegression`, `NvSVRModel`, `RandomForestRegressor`, `RandomForestClassifier`, `XGBRegressor`, `XGBClassifier`, `XGBTrainer`, `load_model` |
| `alphamind.model.composer` | `train_model`, `predict_by_model`, `Composer`, `DataMeta` |
| `alphamind.model.data_preparing` | `prepare_data`, `batch_processing`, `fetch_data_package`, `fetch_train_phase`, `fetch_predict_phase` |
| `alphamind.model.validation` | `sample_index`, `TimeFold`, `walk_forward_splits`, `purged_kfold_splits`, `combinatorial_purged_splits` |
| `alphamind.model.evaluation` | `run_walk_forward`, `run_cpcv`, `daily_ic` |
| `alphamind.model.sampling` | `sample_uniqueness`, `sequential_bootstrap` |
| `alphamind.model.labeling` | `triple_barrier_labels`, `meta_labels` |

Models provide `predict(x)`, `score(x, y)` and `ic(x, y)`. Trainable models
also support `fit(x, y)`. Supply weights to
[`ConstLinearModel`](machine-learning.md#fixed-weight-model) at construction.

`fetch_predict_phase(...)` produces a
[reference-date cross-section](machine-learning.md#prediction-at-the-reference-date).

Trainable models accept `fit(x, y, sample_weight=weights)`. The native
`XGBTrainer` accepts `eval_set=(valid_x, valid_y)` and `eval_sample_weight`.
Its `feature_importance(method="weight")` returns an Arrow table.
See [native XGBoost validation](machine-learning.md#native-xgboost-validation).

The [walk-forward functions](machine-learning.md#walk-forward-validation),
`sample_index`, `purged_kfold_splits` and `daily_ic` are also exported from
`alphamind.api`. The splitters yield `TimeFold` objects with Arrow row
indices for `panel.take(fold.train)` and `panel.take(fold.test)`.

Binary classifiers expose `predict_probability(x, positive_class=...)`.
See [Research validation](research-validation.md) for the shared runner options, Arrow schemas and accounting assumptions. The functions in the reporting, experiments, selection, sampling, labeling and HRP modules above, `run_cpcv` and `combinatorial_purged_splits` are exported from `alphamind.api`.

`prepare_data(..., include_unlabeled=True)` preserves
[prediction rows with missing labels](machine-learning.md#prediction-rows-with-missing-labels).
`fetch_data_package` uses this mode for its prediction buckets.

`DataMeta(..., label_cutoff="prior_session")` and
`fetch_train_phase(..., label_cutoff="prior_session")` opt in to
[training with completed return labels](machine-learning.md#training-with-completed-return-labels).

## Strategies and utilities

| Module | API |
| --- | --- |
| `alphamind.strategy.strategy` | `RunningSetting`, `Strategy` |
| `alphamind.strategy`, `alphamind.api` | `run_rank_backtest(panel, schedule, *, top_n, transaction_cost_bps=None)` |
| `alphamind.strategy.intraday`, `alphamind.api` | `run_intraday_backtest(bars, targets, *, transaction_cost_bps=0.0, return_fills=False)` |
| `alphamind.strategy.intraday`, `alphamind.api` | `run_sql_intraday_backtest(engine, start, end, *, strategy_id, bar_set_id=1, transaction_cost_bps=0.0, return_fills=False)` |
| `alphamind.exceptions.exceptions` | `PortfolioBuilderException` |
| `alphamind.benchmarks.runner` | `run_case`, `run_suite`, `WORKLOADS` |
| `alphamind.bin.cli` | `main` with subcommands `initdb` and `backtest-parquet` |
| `alphamind.utilities` | `alpha_logger`, `map_freq`, `encode`, `decode`, grouped numerical utilities |

`RunningSetting(..., on_infeasible=...)` selects a turnover failure
policy. `Strategy.run(setting, return_diagnostics=True)` returns
`(returns, positions, diagnostics)` as Arrow tables. See
[Strategy backtesting](strategy-backtesting.md#turnover-limits-and-solver-failure).

`run_rank_backtest` returns Arrow tables for returns and positions. Supplying
`transaction_cost_bps` or the CLI's `--transaction-cost-bps`, including zero,
reports net log returns and adds `gross_return` and `transaction_cost`. See
[Ranked turnover and costs](parquet-backtesting.md#target-turnover-and-transaction-costs).

[Intraday bar backtesting](strategy-backtesting.md#intraday-bar-backtesting)
and [SQL replay](strategy-backtesting.md#intraday-backtesting-from-databases)
return `(performance, positions)` as Arrow tables. Set `return_fills=True`
on either function to append a third table of
[per-security fills](strategy-backtesting.md#intraday-fills).

Command-line entry points are `alphamind` and `alphamind-benchmarks`. See
[Ranked backtesting with Parquet](parquet-backtesting.md) for the ranking API
and `alphamind backtest-parquet`, and [Benchmarks](benchmarks.md)
for scheduled performance checks.

# Strategy Backtesting

The database-backed `Strategy` connects data loading, period-by-period model
training, portfolio construction, and execution. If you have Parquet files of
scores and forward returns, start with [Ranked backtesting with Parquet](parquet-backtesting.md).

## Database strategy

For this MySQL example, set `DB_VENDOR=mysql` and `ALPHAMIND_MYSQL_URI` before starting Python. The database must contain the research tables and history used by the selected universe and model.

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
    benchmark=905,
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

`Strategy` and `DataMeta` use the shared `SqlEngine` import. PostgreSQL is the default and `DB_VENDOR=mysql` selects MySQL. Use a matching data-source URI, industry category, and benchmark identifier for the selected backend. See [Databases](databases.md#selecting-a-backend).

## Data preparation

`prepare_backtest_data` reads and joins:

- Factor-expression results.
- Industry matrices.
- Benchmark weights.
- The factor risk model and risk exposures.
- Forward logarithmic returns for securities and indices.

Join keys are `trade_date` and `code`. Missing benchmark weights are filled with zero, and an all-one `total` exposure column and a `benchmark` indicator column are generated. Results are stored in `strategy.total_data`, sorted by date and code.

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
| `bounds` | Box-constraint definitions used by `LinearConstraints` |
| `rebalance_method` | `risk_neutral`, `rank`, `long_short`, `mean_variance`, `target_vol` |
| `executor` | Defaults to `NaiveExecutor`. Assign a replacement to `setting.executor` before calling `run` |
| `turn_over_target` | L1 turnover cap for risk-neutral rebalancing with previous holdings. With the default policy it covers the current candidate set. With an explicit policy it covers the whole portfolio. |
| `on_infeasible` | `"raise"`, `"relax_turnover"`, or `None` for the historical fallback |
| `target_vol` | Supply a nonnegative active-volatility target when selecting `target_vol` |

For ranked construction, call `er_portfolio_analysis` directly with `use_rank`. The strategy does not forward this parameter. Mean-variance and target-volatility methods use the factor risk model fetched through `DataMeta.risk_model`.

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

Executed holdings for each rebalancing date, containing `weight`, `industry`, `er`, `code`, and `trade_date`, joined with `benchmark_weight` and `dx`.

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

## Backtesting considerations

- Define the return holding period and rebalancing frequency explicitly, and do not mistake overlapping windows for independent samples.
- Check that forward returns are complete; database interfaces remove incomplete windows.
- Include transaction costs, tradability, and suspension rules in research assumptions; the current strategy layer does not simulate matching fees automatically.
- Save model dates, input data, and holdings so results remain auditable.

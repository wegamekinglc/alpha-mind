# Portfolio Construction, Constraints, and cvxpy

The portfolio module provides ranked, percentage, long-short, linear, mean-variance, and target-volatility builders. Arrow is used for holdings and risk tables; expected returns, covariance, and bounds use NumPy at the numerical layer.

## Ranked and percentage portfolios

```python
import numpy as np
from alphamind.portfolio.percentbuilder import percent_build
from alphamind.portfolio.rankbuilder import rank_build

n_assets = 25
er = np.linspace(-0.02, 0.02, n_assets)
selected = rank_build(er, use_rank=20).flatten()
weights = selected / selected.sum()

selected_by_percent = percent_build(er, percent=0.1).flatten()
weights_by_percent = selected_by_percent / selected_by_percent.sum()
```

These functions return NumPy arrays of 0/1 indicators with the shape of `er`. Normalize the selected indicators to produce weights. With `groups`, selection runs independently within each group. For finite signals, a false entry in `masks` sends that asset to the end of the ranking. To keep those assets out of the portfolio, ensure the selection count fits the eligible assets in each group. Percentage portfolios use `int(percent * n)` for each selection, which may be zero for small samples.

## Long-short portfolios

```python
from alphamind.portfolio.longshortbulder import long_short_builder

weights = long_short_builder(er, leverage=1.0).flatten()
```

For nonzero signals, the builder scales each column's gross exposure to `leverage`. Positive and negative signals determine direction. Center the signal or add optimization constraints if your portfolio requires net or risk neutrality.

## Linear programming and turnover constraints

```python
from alphamind.portfolio.linearbuilder import linear_builder

size = np.linspace(-1.0, 1.0, n_assets)
lower = np.zeros(n_assets)
upper = np.full(n_assets, 0.05)
risk_exposure = np.column_stack([np.ones(n_assets), size])
risk_target = (np.array([1.0, -0.1]), np.array([1.0, 0.1]))
status, objective, weights = linear_builder(
    er,
    lbound=lower,
    ubound=upper,
    risk_constraints=risk_exposure,
    risk_target=risk_target,
)
```

The builder maximizes `er @ weights` and returns the solver's minimization objective `-er @ weights`. `risk_constraints` has shape `(n_assets, n_constraints)`, and the lower and upper targets define the range of every linear exposure.

Limit L1 turnover relative to current holdings with:

```python
current_weights = np.full(n_assets, 1.0 / n_assets)
status, objective, weights = linear_builder(
    er,
    lower,
    upper,
    risk_exposure,
    risk_target,
    turn_over_target=0.2,
    current_position=current_weights,
)
```

The constraint uses full L1 turnover, `sum(abs(weights - current_weights)) <= 0.2`. Provide both current holdings and a positive `turn_over_target` to activate the limit. With a zero or omitted limit, or without current holdings, the builder solves without this constraint. `method` is accepted for compatibility.

## Mean-variance optimization

```python
import pyarrow as pa

from alphamind.portfolio.meanvariancebuilder import mean_variance_builder
from alphamind.portfolio.riskmodel import FullRiskModel

codes = [f"A{i:02d}" for i in range(n_assets)]
covariance = np.eye(n_assets) * 0.04
covariance_table = pa.table({"code": codes, **dict(zip(codes, covariance.T))})
risk_profile = FullRiskModel(covariance_table).get_risk_profile(codes)
benchmark = current_weights
size_target = benchmark @ size
status, objective, weights = mean_variance_builder(
    er,
    risk_model=risk_profile,
    bm=benchmark,
    lbound=np.zeros(n_assets),
    ubound=np.full(n_assets, 0.2),
    risk_exposure=np.column_stack([np.ones(n_assets), size]),
    risk_target=(np.array([1.0, size_target]), np.array([1.0, size_target])),
    lam=2.0,
)
```

The solver variable is active weight `weights - benchmark`, and the benchmark is added back to the returned value. `lbound` and `ubound` are total-holding bounds, while `risk_target` defines total-portfolio exposure targets. Larger `lam` values strengthen risk penalties relative to the return objective.

See [Risk models](risk-models.md) for the profile format and [`optimize_latest` in the Parquet demo](../examples/parquet_demo/demo.py) for the factor risk path.

## Target volatility

```python
from alphamind.portfolio.meanvariancebuilder import target_vol_builder

status, objective, weights = target_vol_builder(
    er,
    risk_profile,
    benchmark,
    lower,
    upper,
    risk_exposure,
    risk_target,
    vol_target=0.1,
)
```

The target-volatility constraint applies to active weight `weights - benchmark`, thereby constraining active risk rather than the absolute volatility of the total portfolio directly. `vol_target` must be nonnegative.

## Box and linear constraints

```python
from alphamind.portfolio.constraints import (
    BoundaryType,
    LinearConstraints,
    create_box_bounds,
)

bounds = create_box_bounds(
    ["total", "SIZE"],
    BoundaryType.ABSOLUTE,
    l_val=[0.0, -0.05],
    u_val=[0.0, 0.05],
)
exposure = pa.table({"total": np.ones(n_assets), "SIZE": size})
assert set(bounds).issubset(exposure.column_names)
constraints = LinearConstraints(bounds, exposure, backbone=benchmark)
lower_target, upper_target = constraints.risk_targets()
risk_matrix = constraints.risk_exp
```

`LinearConstraints` skips bound names absent from the exposure table.
Check for missing columns before solving. The columns of `risk_exp` and the
entries of both target arrays follow the matching keys in `bounds` order.
Each constraint is centered at `backbone @ exposure`, or zero when the
backbone is omitted.

- `ABSOLUTE`: center plus a fixed offset.
- `RELATIVE`: center multiplied by a relative proportion; the center must be nonnegative.
- `MAXABSREL` / `MINABSREL`: combines absolute and relative thresholds; the parameter is a pair.

The old `Constraints` class remains available but is deprecated; new code should use `LinearConstraints`.

## Reusable DPP + Clarabel optimizers

The low-level classes are `LPOptimizer`, `L1LPOptimizer`, `QuadraticOptimizer`, and `TargetVolOptimizer`. They accept minimization objectives and provide `status()`, `feval()`, and `x_value()`. All four classes default to **Clarabel** and require a DPP-compliant model by default. `is_dpp`, `is_dcp`, `solver`, and `solve_count` expose the model state. Override the solver explicitly with `solver="HIGHS"` or another CVXPY-supported solver when required.

The constructor builds and solves the model once. Call `solve(...)` on the same instance to update data and reuse the cached DPP problem instead of reconstructing it:

```python
from alphamind.portfolio.optimizers import L1LPOptimizer

cons_matrix = np.column_stack((risk_exposure.T, *risk_target))
optimizer = L1LPOptimizer(
    objective=-er,
    cons_matrix=cons_matrix,
    current_pos=current_weights,
    target_turn_over=0.2,
    lbound=lower,
    ubound=upper,
)
assert optimizer.status() in {"optimal", "optimal_inaccurate"}
weights = optimizer.x_value()

next_cons_matrix = cons_matrix.copy()
next_cons_matrix[1, -1] = 0.05
optimizer.solve(
    objective=er,
    cons_matrix=next_cons_matrix,
    current_pos=weights,
    target_turn_over=0.2,
)
assert optimizer.status() in {"optimal", "optimal_inaccurate"}
next_weights = optimizer.x_value()
```

Expected returns, asset bounds, and linear-constraint targets are DPP parameters. L1 models additionally parameterize current positions and turnover; quadratic models parameterize `penalty`; target-volatility models parameterize `target_vol` through an internal variance limit. Every solve returns the optimizer instance and increments `solve_count`.

The model structure is fixed at construction, including asset count, which bounds are present, constraint exposures, and covariance or factor-risk arrays. The values in the final two `cons_matrix` columns can change between solves. Construct a new optimizer to change the structure or risk model. Setting `use_dpp=False` disables the constructor's compliance check.

When passing `cons_matrix` directly, each row has the format `[exposure coefficients..., lower bound, upper bound]`, for `n_assets + 2` columns.

The high-level `linear_builder`, `mean_variance_builder`, and `target_vol_builder` use the same DPP + Clarabel defaults, but they are intentionally one-shot convenience functions and construct a fresh optimizer per call. For repeated rebalancing with changing data, retain a low-level optimizer and call `solve(...)` so the DPP cache can actually be reused.

## Holding drift with returns

```python
from alphamind.portfolio.evolver import evolve_positions

dx_return = np.log1p(np.linspace(-0.01, 0.01, n_assets))
drifted_weights = evolve_positions(next_weights, dx_return)
```

`dx_return` is a logarithmic return. The function first adjusts weights for price changes, then preserves the total absolute leverage from before the adjustment.

## Feasibility and status

- The one-shot builders return `(status, objective, weights)` for `optimal` and `optimal_inaccurate`, and raise `PortfolioBuilderException` for other solve statuses. Check constraint residuals before using an inaccurate solution.
- Low-level optimizers expose the solver status through `status()`. For statuses other than `optimal` and `optimal_inaccurate`, `x_value()` returns `None` and `feval()` returns infinity for `infeasible` or NaN otherwise.
- When total weight is 1, the sum of asset upper bounds must be at least 1.
- Too many fixed exposure targets, a benchmark outside its bounds, or an excessively tight turnover limit can make the problem infeasible.
- Do not check only the weight sum; also check bounds, exposures, turnover, and finite values.

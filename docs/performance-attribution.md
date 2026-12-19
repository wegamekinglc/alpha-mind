# Performance, Turnover, and Risk Attribution

## Portfolio settlement

`simple_settle` calculates weight-and-return contributions and summarizes them by industry and in total:

```python
from alphamind.settlement.simplesettle import simple_settle

result = simple_settle(
    weights,
    dx_return,
    groups=industry,
    benchmark=benchmark_weights,
)
```

The output is an Arrow table:

- `industry`: industry name; the final row is `total`.
- `er`: sum of net weight multiplied by return within the group.
- `ic`: correlation between weights and returns within the group.

When `benchmark` is supplied, `weights - benchmark` is used as net weight; otherwise, raw weights are used. Return values are multiplied directly using the caller's convention; the function does not convert automatically between logarithmic and simple returns.

## Turnover

```python
import pyarrow as pa

from alphamind.analysis.calculators import calculate_turn_over

positions = pa.table(
    {
        "trade_date": dates,
        "code": codes,
        "weight": weights,
        "benchmark_weight": benchmark_weights,
    }
)
turnover = calculate_turn_over(positions)
```

A separate turnover series is calculated for every column other than `trade_date` and `code`. The formula is:

```text
sum(abs(current_weight - previous_weight))
```

Use one row per date and security. The Arrow result has one row per date, in chronological order. The first period is measured against an empty portfolio, and securities that disappear or appear are assigned zero weight as needed. Executors use the same full L1 convention.

## Reconcile intraday fills

Request [intraday fills](strategy-backtesting.md#intraday-fills) with
`return_fills=True` on either replay function. Group trades by `timestamp`,
the execution bar's end label. Amounts and fees use units of initial NAV
(1.0). Divide each bar's totals by its shared **pre-fee opening NAV** to
recover the fractions in `performance`.

| Performance column | Calculation for each execution bar |
| --- | --- |
| `turn_over` | `sum(abs(notional_delta)) / open_nav` |
| `transaction_cost` | `sum(fee) / open_nav` |

Bars without fills contribute zero to both columns. Keep those bars when
aligning the totals. The net simple `return` uses the previous **closing**
NAV as its denominator. A price gap can change the value of the incoming
holdings before the trades execute.

In this example, the first signal buys A and the second switches to B.
The last signal expires. The same targets run twice at five basis points,
first at constant prices and then with A opening at 120 on the last bar.

```python
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.api import run_intraday_backtest


def reconcile(performance, fills):
    trades = fills.append_column("traded", pc.abs(fills["notional_delta"]))
    totals = trades.group_by("timestamp").aggregate(
        [("traded", "sum"), ("fee", "sum"), ("open_nav", "min"), ("open_nav", "max")]
    )
    nav = totals["open_nav_min"]
    assert nav.equals(totals["open_nav_max"])
    assert np.all(nav.to_numpy() > 0)
    rows = pc.index_in(performance["timestamp"], value_set=totals["timestamp"])
    for amount, metric in [("traded_sum", "turn_over"), ("fee_sum", "transaction_cost")]:
        fractions = pc.divide(totals[amount], nav)
        expected = pc.fill_null(pc.take(fractions, rows), 0.0)
        np.testing.assert_allclose(performance[metric], expected, rtol=0, atol=1e-12)


times = [datetime(2026, 12, 7, 1, minute, tzinfo=timezone.utc) for minute in (31, 32, 33)]
targets = pa.table({"timestamp": times, "code": ["A", "B", "A"], "weight": [1.0] * 3})
for last_open, sale, purchase, final_nav in [
    (100.0, -1.0, 0.9995, 0.99850025),
    (120.0, -1.2, 1.1995, 1.19830025),
]:
    bars = pa.table(
        {
            "timestamp": [t for t in times for _ in range(2)],
            "code": ["A", "B"] * 3,
            "open": [100.0] * 4 + [last_open, 100.0],
            "close": [100.0] * 6,
        }
    )
    performance, positions, fills = run_intraday_backtest(
        bars, targets, transaction_cost_bps=5, return_fills=True
    )
    assert fills["code"].to_pylist() == ["A", "A", "B"]
    assert fills["timestamp"].to_pylist() == [times[1], times[2], times[2]]
    assert fills["signal_timestamp"].to_pylist() == [times[0], times[1], times[1]]
    np.testing.assert_allclose(fills["notional_delta"], [1.0, sale, purchase], rtol=0, atol=1e-12)
    assert abs(performance["nav"][-1].as_py() - final_nav) < 1e-12
    reconcile(performance, fills)
```

In the gap case, A's sale brings in 1.2 and the portfolio spends 1.1995
on B. The last bar's turnover is `2.3995 / 1.1995` and its cost fraction
is `0.00119975 / 1.1995`. The previous close was 0.9995, so the net bar
return is `1.19830025 / 0.9995 - 1`.

## Security-level risk attribution

```python
from alphamind.analysis.riskanalysis import risk_analysis

explained, exposure = risk_analysis(
    net_weights=active_positions,
    next_bar_returns=return_table,
    risk_table=risk_exposure,
)
```

Use matching row counts. Tables with both keys align to holdings by `trade_date` and `code`. Inputs without complete keys must follow the holdings order.

- `net_weights`: `trade_date`, optional `code`, and `weight`.
- `next_bar_returns`: the `return` column corresponding to holdings.
- `risk_table`: every non-key column is treated as a risk factor.

The regression runs independently for each date. The `explained` Arrow table retains the holdings' keys and contains `idiosyncratic` and one return-contribution column per risk factor. These contribution columns sum to `weight * return` for each row. The second Arrow table, `exposure`, now gives actual portfolio exposure to each factor, the sum of weight times loading over the date. Earlier versions used the first security's weight times a regression coefficient. Pass `return_factor_returns=True` to receive a third table of daily regression coefficients. For each factor, its exposure times its coefficient equals its aggregate return contribution. Use `aggregate_attribution(explained)` for portfolio return contributions.

## Portfolio performance attribution

```python
from alphamind.analysis.perfanalysis import perf_attribution_by_pos

attribution = perf_attribution_by_pos(active_positions, return_table, risk_exposure)
```

This function aggregates `risk_analysis` by `trade_date`, with one row per trading day, and contribution columns sum to the weighted input return before any separate trading fees. Results can be saved directly as Parquet. When a security-level `explained` table already exists, use `aggregate_attribution(explained)` to aggregate it directly and avoid repeating risk decomposition.

Use [portfolio_report and return_report](research-validation.md#portfolio-accounting) for realized windows, trading fees, NAV and reconciliation to net returns.

## Basic backtest-result checks

```python
import numpy as np
from alphamind.data.arrow import to_numpy

values = to_numpy(attribution, ["idiosyncratic", "BETA", "SIZE"], dtype=float)
assert np.isfinite(values).all()
```

Practical checks should also include:

1. Whether holdings, returns, and risk tables match by date and code on every row.
2. Whether active weights use the same benchmark.
3. Whether turnover uses the same convention as the execution pipeline.
4. Whether risk-return decomposition covers every non-key column.
5. Whether summed return contributions reconcile with an independently calculated `weight @ return`.

The demo generates security-level, risk-exposure, and daily portfolio attribution results.

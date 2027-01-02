# Performance, Turnover, and Risk Attribution

## Portfolio settlement

`simple_settle` summarizes one cross-section by industry and in total.
Keep weights, returns, group labels and benchmark weights in the same
security order. This example uses simple returns for A, B, C and D.

```python
import numpy as np

from alphamind.settlement.simplesettle import simple_settle

weights = np.array([0.375, 0.125, 0.375, 0.125])
benchmark_weights = np.full(4, 0.25)
simple_returns = np.array([0.04, 0.01, -0.02, -0.03])
industry = ["Bank", "Bank", "Auto", "Auto"]
result = simple_settle(
    weights,
    simple_returns,
    groups=industry,
    benchmark=benchmark_weights,
)
assert result["industry"].to_pylist() == ["Auto", "Bank", "total"]
assert np.isclose(result["er"][-1].as_py(), 0.005)
```

The output is an Arrow table:

- `industry`: industry name; the final row is `total`.
- `er`: sum of net weight multiplied by return within the group.
- `ic`: correlation between weights and returns within the group.

When `benchmark` is supplied, `weights - benchmark` is used as net weight; otherwise, raw weights are used. Return values are multiplied directly using the caller's convention; the function does not convert automatically between logarithmic and simple returns.

## Turnover

The two dates below arrive out of order. Code zero remains in the
portfolio while code 2 replaces code 1.

```python
from datetime import date

import pyarrow as pa

from alphamind.analysis.calculators import calculate_turn_over

first, second = date(2026, 1, 5), date(2026, 1, 6)
positions = pa.table(
    {
        "trade_date": [second, first, second, first],
        "code": pa.array([0.0, 1.0, 2.0, -0.0], type=pa.float32()),
        "weight": [0.75, 0.5, 0.25, 0.5],
        "benchmark_weight": [0.75, 0.25, 0.25, 0.75],
    }
)
turnover = calculate_turn_over(positions)
assert turnover["weight"].to_pylist() == [1.0, 1.0]
assert turnover["benchmark_weight"].to_pylist() == [1.0, 0.5]
```

`calculate_turn_over` returns an Arrow table with one row per date in
chronological order. Each column other than `trade_date` and `code` produces
a separate `float64` series of `sum(abs(current_weight - previous_weight))`.
The first period starts in cash. Absent securities have weight zero.
On the second date, the portfolio adds 0.25 to code zero, sells 0.5 of
code 1 and buys 0.25 of code 2. The benchmark keeps 0.75 in code zero
and moves only 0.25 from code 1 to code 2. Changing the sign of a zero
code adds no turnover.

Use one row per date and security. For repeated keys with finite weights,
`calculate_turn_over` uses the last value for each weight column.
[`portfolio_report`](research-validation.md#portfolio-accounting) rejects
duplicate keys.

### Rebalancing to unchanged weights

Two 50% targets stay the same after A gains 20% and B loses 20%.
`calculate_turn_over` and the default `portfolio_report` compare the targets,
so the second turnover is zero. To measure the trades needed to restore
equal weights, use [drifted turnover](research-validation.md#turnover-after-market-moves).

```python
from datetime import date, datetime, timezone
from math import isclose, log1p

import pyarrow as pa

from alphamind.api import portfolio_report

first, second, end = (date(2026, 1, d) for d in (5, 6, 7))
decision = datetime(2026, 1, 5, 7, 1, tzinfo=timezone.utc)
released = datetime(2026, 1, 6, 7, 0, tzinfo=timezone.utc)
holdings = pa.table(
    {
        "trade_date": [first, first, second, second],
        "label_end_date": [second, second, end, end],
        "decision_at": [decision] * 2 + [decision.replace(day=6)] * 2,
        "published_at": [released, released, None, None],
        "code": ["A", "B"] * 2,
        "weight": [0.5] * 4,
        "dx": [log1p(0.2), log1p(-0.2), 0.0, 0.0],
    }
)
fees = dict(transaction_cost_bps=10)
snapshot = portfolio_report(holdings, **fees)["performance"]
drifted = portfolio_report(
    holdings, turnover_basis="drifted", return_available_at_col="published_at", **fees
)["performance"]
assert snapshot["turn_over"].to_pylist() == [1.0, 0.0]
assert isclose(snapshot["nav"][-1].as_py(), 0.999)
assert isclose(drifted["turn_over"][1].as_py(), 0.2 / 0.999)
assert isclose(drifted["nav"][-1].as_py(), 0.9988)
```

Both January 5 returns arrive at 07:00 UTC on January 6. The
[publication check](research-validation.md#check-return-publication-times)
would fail if either arrived at the 07:01 decision. The last returns
still enter NAV, but no later decision needs their publication times.

After the first fee, cash is −0.001. The securities are worth 0.6 and
0.4 at the next decision. Each new target is worth `0.999 / 2 = 0.4995`.
Selling 0.1005 of A and buying 0.0995 of B costs another 0.0002 in
initial NAV units. The reported fee fraction is `0.0002 / 0.999`.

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

### What the period report verifies

[`intraday_period_report`](strategy-backtesting.md#intraday-period-reports)
checks each bar before summing amounts. Every fill on the **first bar
with trades** must have `open_nav` exactly 1.0 because the replay starts
in cash. This check applies once across all periods and is skipped if
there are no trades. All fills on each later bar must share a finite,
positive `open_nav`.

The report sums absolute trade amounts and fees with `math.fsum` for each
bar, so reordering fills in a large basket preserves reconciliation. It
checks both ratios above with absolute tolerance `1e-12` and zero relative
tolerance. Positive turnover requires a fill even for a tiny residual trade. A bar
without fills must have exactly zero turnover and cost. When both tables
include `signal_timestamp`, each fill must agree with performance and
point to the preceding bar. When both `fill_price` and `quantity_delta`
are present, price must be positive and their product must match
`notional_delta`. This product and the compounded closing NAV use
`rtol=1e-9` and `atol=1e-12`.

With only three tables, scaling every quantity, notional, fee and opening
NAV on a later bar by the same factor can preserve both ratios while
changing period totals. [Supply quotes and closing positions](strategy-backtesting.md#verify-opening-nav)
to check each fill against an independent opening valuation. For signed
weights `w` from the previous close, the calculation includes cash.

```text
open_nav = previous_nav * ((1 - sum(w)) + sum(w * current_open / previous_close))
```

In the gap example, the previous close left −0.0005 in cash and 0.01
shares of A. At 120 the opening NAV is `-0.0005 + 0.01 * 120 = 1.1995`.
Doubling that value and all the trade amounts would now raise `ValueError`.

- Each bar's finite, nonnegative `leverage` must be positive exactly when
  any closing weight is nonzero. Even a tiny holding counts. The sum of
  absolute weights and the reconstructed opening NAV use `rtol=1e-9` and
  `atol=1e-12`. The first traded bar still requires exactly 1.0.
- Each `fill_price`, when supplied, must equal the execution bar's `open`
  **exactly** after conversion to `float64`, even without `quantity_delta`.
  With just the five required fill columns, the report still checks the
  quote key and opening NAV. It cannot verify an omitted execution price.

### When closing weights lose precision

The optional opening NAV check can reject an unmodified replay. In this
zero-fee example the first target buys 0.9 shares of A at 1, leaving 0.1
in cash. A closes at 100 million and reopens at 1. The replay still holds
0.9 shares, so the opening NAV before the second trade is exactly 1.

```python
from datetime import date, datetime, timezone

import numpy as np
import pyarrow as pa

from alphamind.api import intraday_period_report, run_intraday_backtest

times = [datetime(2026, 1, 6, 1, m, tzinfo=timezone.utc) for m in (31, 32, 33)]
bars = pa.table(
    {"timestamp": times, "code": ["A"] * 3, "open": [1.0] * 3, "close": [1.0, 1e8, 1e8]}
)
targets = pa.table({"timestamp": times[:2], "code": ["A"] * 2, "weight": [0.9, 0.5]})
periods = pa.table(
    {
        "timestamp": times,
        "trade_date": [date(2026, 1, 5)] * 3,
        "period_end": [date(2026, 1, 6)] * 3,
    }
)
performance, positions, fills = run_intraday_backtest(bars, targets, return_fills=True)
assert fills["open_nav"][-1].as_py() == 1.0
assert intraday_period_report(performance, fills, periods).num_rows == 1
with np.testing.assert_raises_regex(ValueError, "open_nav"):
    intraday_period_report(performance, fills, periods, bars=bars, closing_positions=positions)
```

The second bar closes with NAV `90000000.1` and a stored `float64` weight
of `0.9999999988888889`. Inferring cash as `(1 - weight) * nav` magnifies
the rounding error. The report reconstructs `0.999999998393141` at the
next open. The gap of about `1.607e-9` exceeds the allowed `1.001e-9`.
Changing the first target to 1.0 leaves no cash and the check passes.

The report scales extreme price ratios to avoid intermediate overflow.
More precise arithmetic cannot recover digits lost in the stored weight.
To investigate a mismatch, compare the fill with cash plus the carried
quantities valued at the new opening prices. The three-table report uses
the supplied opening NAV and cannot independently confirm it.

## Security-level risk attribution

Reuse the weights and simple returns from [portfolio settlement](#portfolio-settlement).
Here the exposure rows arrive in reverse order.

```python
from datetime import date

import pyarrow as pa

from alphamind.analysis.riskanalysis import risk_analysis

keys = {"trade_date": [date(2026, 1, 5)] * 4, "code": ["A", "B", "C", "D"]}
active_positions = pa.table({**keys, "weight": weights - benchmark_weights})
return_table = pa.table({**keys, "return": simple_returns})
risk_exposure = pa.table(
    {**keys, "BETA": [1.0, 1.1, 0.9, 1.2], "SIZE": [-0.4, 0.2, 0.3, -0.1]}
).take([3, 2, 1, 0])
explained, exposure = risk_analysis(
    net_weights=active_positions,
    next_bar_returns=return_table,
    risk_table=risk_exposure,
)
assert explained["code"].equals(active_positions["code"])
assert np.isclose(exposure["BETA"][0].as_py(), -0.05)
assert np.isclose(exposure["SIZE"][0].as_py(), -0.025)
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
assert np.isclose(values.sum(), (weights - benchmark_weights) @ simple_returns)
```

Practical checks should also include:

1. Whether holdings, returns, and risk tables match by date and code on every row.
2. Whether active weights use the same benchmark.
3. Whether turnover uses the same convention as the execution pipeline.
4. Whether risk-return decomposition covers every non-key column.
5. Whether summed return contributions reconcile with an independently calculated `weight @ return`.

The [Parquet demo](../examples/parquet_demo/README.md#workflow-and-code-entry-points)
writes security contributions, factor exposures and portfolio attribution
for its final decision date.

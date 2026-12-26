# Factor Expressions

Alpha-Mind expressions are defined in `alphamind.formula` and bound to calc-flow-python by `Transformer`. Expressions can process local Arrow tables or define factors for `SqlEngine.fetch_factor*`.

## Basic usage

```python
import datetime as dt
import pyarrow as pa

from alphamind.data import Transformer
from alphamind.formula import LAST, MA, SHIFT, CSRank

source = pa.table(
    {
        "trade_date": [dt.date(2026, 1, 5)] * 2 + [dt.date(2026, 1, 6)] * 2,
        "code": ["A", "B", "A", "B"],
        "close": [10.0, 20.0, 11.0, 19.0],
        "raw_momentum": [0.1, 0.3, 0.4, 0.2],
    }
)
expressions = {
    "raw": LAST("close"),
    "lag_1": SHIFT("close", 1),
    "mean_2": MA(2, "close"),
    "cross_section_rank": CSRank("raw_momentum"),
}
transformer = Transformer(expressions)
result = transformer.transform("code", source)
assert result["lag_1"].to_pylist() == [None, None, 10.0, 20.0]
```

`Transformer(expressions)` also accepts a single string, expression, list, or tuple. For a dictionary, keys are output names and values are expressions or raw column names. `transformer.names` is sorted by output name, and `transformer.dependency` lists the required input columns.

## Expression catalog

| Category | API | Description |
| --- | --- | --- |
| Columns and constants | `LAST(x)`, `Literal(value)` | Read a column or create a constant; string columns are supported directly |
| Time-series lag | `SHIFT(x, periods)` | Lag within each `code`; periods must be at least 1 |
| Rolling windows | `MA`, `STD`, `SUM`, `MAX`, `MIN` | Arguments are `(window, x)`; incomplete windows produce null |
| Exponential window | `EMA(window, x)` | Both span and minimum window are `window` |
| Technical indicator | `MACD(x, short=12, long=26)` | `short` must be less than `long` |
| Cross-sectional rank | `CSRank(x, groups=None)` | One-based rank within each trading day and group |
| Cross-sectional percentile | `CSQuantiles(x, groups=None)` | Returns a percentile, not a bucket number |
| Cross-sectional residual | `CSRes(x, risk, groups=None)` | Regress on risk exposures and return residuals |
| Cross-sectional top/bottom | `CSTopN(x, n, groups=None)`, `CSBottomN(x, n, groups=None)` | Return Boolean indicators for the highest or lowest N values per trading day and group |

## Arithmetic composition

Expressions support `+`, `-`, `*`, `/`, `**`, `^`, and unary negation. `^` also denotes exponentiation, not bitwise XOR.

```python
from alphamind.formula import LAST, MA, SHIFT
from alphamind.formula.expressions import Literal

spread = LAST("close") / MA(20, "close") - Literal(1.0)
acceleration = MA(5, "close") - SHIFT(MA(5, "close"), 1)
composite = 0.6 * LAST("momentum") + 0.4 * LAST("value")
```

Integer literals are normalized to floating-point constants during arithmetic to keep calculations consistent across backends.

## Cross-sectional groups

Cross-sectional expressions group by `trade_date` by default. `groups` adds grouping fields:

```python
from alphamind.formula import CSRank

industry_rank = CSRank("momentum", groups="industry")
region_industry_rank = CSRank("momentum", groups=["region", "industry"])
```

These grouping columns must be present in the input. Time-series and cross-sectional expressions also require `trade_date` and the entity column specified as the first argument to `transform`.

For revised inputs, [align releases](arrow-data.md#choose-the-cutoff-before-ranking)
before calling `Transformer`. Use `cutoff_by=["trade_date", "industry"]` for
the industry rank above. If the same inputs also feed a market-wide rank,
use `cutoff_by=["trade_date"]` so every industry meets the earliest decision.

For a changing universe, `fetch_factor_range` uses the members on each
observation date for every cross-sectional operation. The order of nested
operations matters when a security joins or re-enters the universe.

- `CSRank(MA(2, "momentum"))` can use an earlier price or factor observation
  from outside the universe to compute the average. Only current members
  participate in the rank.
- `MA(2, CSRank("momentum"))` needs two ranks. A nonmember has no rank on
  that observation, so a two-row window containing it yields null.

You can combine overall and industry ranks in one expression, such as
`CSRank("momentum") - CSRank("momentum", groups="industry")`. The transformer
aligns both results to the same date and entity order before subtraction.

For a standalone Arrow panel, pass the name of a Boolean member column as
`transformer.transform("code", panel, membership="is_member")`. This keeps
the history rows in the result. Filter to members after attaching the ordered
keys. Omitting `membership` includes all rows with valid grouping keys.

## Input ordering and output keys

When any expression requires ordering, `Transformer` drops rows with null date, entity, or cross-sectional group keys and sorts the remaining rows by `trade_date` and entity before calculating. Use unique `(trade_date, code)` keys for a well-defined sequence. For this example, attach keys to the Arrow result with:

```python
from alphamind.data.arrow import drop_nulls, with_column

ordered = drop_nulls(source, ["trade_date", "code"], drop_nan=False)
ordered = ordered.sort_by([("trade_date", "ascending"), ("code", "ascending")])
features = transformer.transform("code", ordered)
features = with_column(features, "trade_date", ordered["trade_date"])
features = with_column(features, "code", ordered["code"])
```

When expressions use additional grouping fields, include their names in the `drop_nulls` call above. Leave null values in windowed factor columns until after calculation so the window still uses the original sequence. For formulas that only reference or combine columns row by row, the transformer preserves the input row order.

## Serialization

```python
from alphamind.formula import SHIFT, decode_formula, encode_formula

formula = SHIFT("close", 1)
encoded = encode_formula(formula)
restored = decode_formula(encoded)
assert restored.fields == ["close"]
```

`encode_formula` accepts one expression and returns a dictionary containing its serialized form, type, dependencies, and window. Encode expressions individually when working with a named factor dictionary. Model descriptions store and restore their own expressions when loaded. Only decode serialized content from a trusted source.

See [`calculate_features` in the Parquet demo](../examples/parquet_demo/demo.py) for a complete expression example.

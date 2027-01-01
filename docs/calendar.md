# Trading Calendars and Rebalancing Schedules

Trading-calendar functionality is located in `alphamind.data.calendar` and uses dal-python. The default Chinese market calendar is named `china.sse`, which maps internally to DAL's `CN.SSE`; `china.ib` maps to `CN.IB`.

## Checking trading days and listing ranges

```python
from alphamind.data.calendar import bizDatesList, isBizDay

assert isBizDay("china.sse", "20260105")
dates = bizDatesList("china.sse", "2026-01-05", "2026-01-16")
```

`bizDatesList` returns a list of `datetime.datetime` values for business days
in the inclusive date range. It returns an empty list when the start date
is later than the end date. Pass `date` or `datetime` objects, or strings in
`YYYY-MM-DD`, `YYYYMMDD`, or `YYYY-MM-DD HH:MM:SS` format.

## Date offsets

```python
from alphamind.data.calendar import BizDayConventions, advanceDateByCalendar

next_business_day = advanceDateByCalendar("china.sse", "2026-01-05", "1b")
next_week = advanceDateByCalendar("china.sse", "2026-01-05", "1w")
previous_business_day = advanceDateByCalendar("china.sse", "2026-01-05", "-1b")
```

`Period` supports these units:

| Unit | Meaning | Examples |
| --- | --- | --- |
| `b` | Business day | `5b`, `-3b` |
| `d` | Calendar day | `1d` |
| `w` | Week | `2w` |
| `m` | Month | `1m` |
| `y` | Year | `1y` |

After a non-business-day unit is applied, the result is adjusted according to a business-day convention. Available conventions are `Following`, `Preceding`, `ModifiedFollowing`, and `Unadjusted`.

## Generating a rebalancing schedule

```python
from alphamind.data.calendar import DateGeneration, makeSchedule

weekly = makeSchedule(
    "2026-01-05",
    "2026-03-31",
    "1w",
    calendar="china.sse",
    dateRule="following",
    dateGenerationRule=DateGeneration.Forward,
)
monthly = makeSchedule(
    "2026-01-01",
    "2026-12-31",
    "1m",
    dateGenerationRule=DateGeneration.Backward,
)
```

- `Forward` applies `dateRule` when adjusting the start date and stepping toward the end date.
- `Backward` uses the `Preceding` convention when adjusting the end date and stepping backward. It returns values in chronological order.
- Frequency must be positive; the offset function itself permits negative periods.
- The return value is a list of `datetime.datetime` values. For a reversed date range it is empty.

```python
import pyarrow as pa
from alphamind.data import write_parquet

schedule = pa.table({"trade_date": weekly})
write_parquet(schedule, "schedule.parquet")
```

## Return horizons and frequency

`SqlEngine.fetch_dx_return*` sums `horizon + 1` forward log returns per security or index, beginning at observation `offset + 1` after the reference row. With `horizon=0` and `offset=0`, the window contains just the next observation. `Strategy` uses `map_freq(freq)` as its horizon and sets `offset=1`. Convert logarithmic returns to simple returns with:

```python
import numpy as np

dx = np.array([0.01, -0.02])
simple_return = np.expm1(dx)
```

Calendar functions handle dates only; they do not verify that local Parquet data actually contains those dates. File-based research workflows must still join or filter the schedule against the data keys.

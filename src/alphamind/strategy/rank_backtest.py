from __future__ import annotations

import math
from datetime import date
from decimal import Context, Decimal, localcontext
from numbers import Integral, Real

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import _as_table, timestamp_scalar, validate_unique_keys
from alphamind.execution.naiveexecutor import NaiveExecutor

_DATE = pa.timestamp("us", tz="UTC")
_FIRST_DATE = timestamp_scalar(date.min)
_LAST_DATE = timestamp_scalar(date.max)
_RETURNS = pa.schema(
    [
        ("trade_date", _DATE),
        ("period_end", _DATE),
        ("return", pa.float64()),
        ("turn_over", pa.float64()),
    ]
)
_NET_RETURNS = pa.schema(
    [*_RETURNS, ("gross_return", pa.float64()), ("transaction_cost", pa.float64())]
)
_POSITIONS = pa.schema([("trade_date", _DATE), ("code", pa.string()), ("weight", pa.float64())])


def _required_table(data, source, names):
    table = _as_table(data)
    for name in names:
        if table.schema.get_field_index(name) < 0:
            raise ValueError(f"{source} requires exactly one {name} column")
    return table.select(names)


def _trading_dates(column, field):
    data_type = column.type
    if column.null_count:
        raise ValueError(f"{field} contains a null date")
    try:
        if pa.types.is_string(data_type) or pa.types.is_large_string(data_type):
            if pc.any(
                pc.invert(pc.match_substring_regex(column, r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"))
            ).as_py():
                raise ValueError(f"{field} must contain ISO dates")
            column = pc.cast(column, pa.date32())
        elif not (
            pa.types.is_date(data_type)
            or pa.types.is_timestamp(data_type)
            or pa.types.is_null(data_type)
        ):
            raise ValueError(f"{field} must contain Arrow dates, timestamps or ISO dates")
        if pa.types.is_timestamp(column.type):
            column = pc.cast(column, pa.timestamp(column.type.unit, tz="UTC"))
        else:
            column = pc.cast(column, _DATE)
        if pc.any(pc.not_equal(column, pc.floor_temporal(column, unit="day"))).as_py():
            raise ValueError(f"{field} must be midnight UTC")
        dates = pc.cast(column, _DATE)
        bounds = pc.min_max(dates)
        if (
            pc.less(bounds["min"], _FIRST_DATE).as_py()
            or pc.greater(bounds["max"], _LAST_DATE).as_py()
        ):
            raise ValueError(f"{field} date is out of range")
        return dates
    except pa.ArrowException as exc:
        raise ValueError(f"Invalid {field}: {exc}") from exc


def _numeric_column(column, field):
    data_type = column.type
    if not (
        pa.types.is_floating(data_type)
        or pa.types.is_integer(data_type)
        or pa.types.is_decimal(data_type)
        or pa.types.is_null(data_type)
    ):
        raise ValueError(f"{field} must be numeric")
    # The output contract allows rounding to float64.
    return pc.cast(column, pa.float64(), safe=False)


def _rank_panel(data):
    panel = _required_table(data, "panel", ["trade_date", "code", "score", "dx"])
    codes = panel["code"]
    if not (pa.types.is_string(codes.type) or pa.types.is_large_string(codes.type)):
        raise ValueError("panel code must be an Arrow UTF-8 string")
    if pc.any(pc.equal(codes, "")).as_py():
        raise ValueError("panel code must be non-empty")
    panel = pa.table(
        {
            "trade_date": _trading_dates(panel["trade_date"], "panel trade_date"),
            "code": pc.cast(codes, pa.string()),
            "score": _numeric_column(panel["score"], "score"),
            "dx": _numeric_column(panel["dx"], "dx"),
        }
    )
    validate_unique_keys(panel, ["trade_date", "code"], "panel")
    return panel.sort_by([("trade_date", "ascending")])


def _rank_schedule(data):
    schedule = _required_table(data, "schedule", ["trade_date", "period_end"])
    if not schedule.num_rows:
        raise ValueError("schedule is empty")
    schedule = pa.table(
        {name: _trading_dates(schedule[name], f"schedule {name}") for name in schedule.column_names}
    )
    validate_unique_keys(schedule, ["trade_date"], "schedule")
    schedule = schedule.sort_by([("trade_date", "ascending")])
    dates, ends = schedule["trade_date"], schedule["period_end"]
    for index, (day, end) in enumerate(zip(dates.to_pylist(), ends.to_pylist())):
        if day >= end:
            raise ValueError(f"period_end must be after trade_date {day.date()}")
        if index + 1 < schedule.num_rows and end != dates[index + 1].as_py():
            raise ValueError(f"period_end must equal the next trade_date after {day.date()}")
    return schedule


def _fee_rate(bps):
    message = "transaction_cost_bps must be a finite nonnegative real number"
    if isinstance(bps, (bool, np.timedelta64)) or not isinstance(bps, (Real, Decimal)):
        raise ValueError(message)
    try:
        value = float(bps)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(value) or bps < 0:
        raise ValueError(message)
    return value / 10_000


def _net_log_return(gross: float, cost: float, day: date) -> float:
    """Compute log(exp(gross) - cost) without exponentiating gross."""
    if cost == 0:
        return gross
    difference = math.log(cost) - gross
    if abs(difference) <= math.log(2):
        # Rounding log(cost) to float can erase the sign of a small multiplier.
        with localcontext(Context(prec=80)):
            precise = Decimal.from_float(cost).ln() - Decimal.from_float(gross)
        if precise < 0:
            return gross + math.log(-math.expm1(float(precise)))
    elif difference < 0:
        return gross + math.log1p(-math.exp(difference))
    raise ValueError(f"Nonpositive net multiplier for trade_date {day}")


def run_rank_backtest(
    panel, schedule, *, top_n: int, transaction_cost_bps: float | None = None
) -> tuple[pa.Table, pa.Table]:
    """Return decision-dated log returns and equal-weight holdings from ranked Arrow inputs.

    Supplying a rate, including zero, makes return net of target turnover costs.
    The extra columns report the gross log return and cost as a fraction of starting NAV.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    top_n = int(top_n)
    fee_rate = None if transaction_cost_bps is None else _fee_rate(transaction_cost_bps)
    panel = _rank_panel(panel)
    schedule = _rank_schedule(schedule)
    panel_dates = pc.cast(panel["trade_date"], pa.int64()).to_numpy()
    decisions = pc.cast(schedule["trade_date"], pa.int64()).to_numpy()
    starts = np.searchsorted(panel_dates, decisions, side="left")
    stops = np.searchsorted(panel_dates, decisions, side="right")
    executor = NaiveExecutor()
    returns = []
    holdings = []
    for index, (start, stop) in enumerate(zip(starts, stops)):
        day = schedule["trade_date"][index].as_py()
        if start == stop:
            raise ValueError(f"panel has no rows for trade_date {day.date()}")
        period = panel.slice(int(start), int(stop - start))
        candidates = period.filter(pc.is_finite(period["score"]))
        if candidates.num_rows < top_n:
            raise ValueError(f"Fewer than {top_n} finite scores for trade_date {day.date()}")
        selected = candidates.sort_by([("score", "descending"), ("code", "ascending")])
        selected = selected.slice(0, top_n).sort_by([("code", "ascending")])
        log_returns = selected["dx"].to_pylist()
        for code, value in zip(selected["code"].to_pylist(), log_returns):
            if value is None or not math.isfinite(value):
                raise ValueError(f"Invalid dx for trade_date {day.date()}, code {code!r}")
        maximum = max(log_returns)
        log_return = maximum + math.log(
            math.fsum(math.exp(value - maximum) for value in log_returns) / top_n
        )
        target = pa.Table.from_arrays(
            [selected["trade_date"], selected["code"], pa.repeat(1.0 / top_n, top_n)],
            schema=_POSITIONS,
        )
        turn_over, executed = executor.execute(target)
        holdings.append(executed)
        row = {
            "trade_date": day,
            "period_end": schedule["period_end"][index].as_py(),
            "return": log_return,
            "turn_over": turn_over,
        }
        if fee_rate is not None:
            cost = turn_over * fee_rate
            row["gross_return"] = log_return
            row["transaction_cost"] = cost
            row["return"] = _net_log_return(log_return, cost, day.date())
        returns.append(row)
    schema = _RETURNS if fee_rate is None else _NET_RETURNS
    return pa.Table.from_pylist(returns, schema=schema), pa.concat_tables(holdings)

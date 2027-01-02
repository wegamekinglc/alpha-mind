"""Decision-dated, cost-aware accounting for completed non-overlapping periods."""

import math
from typing import Literal, NamedTuple, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.analysis._opening_nav import check_opening_nav
from alphamind.analysis.calculators import _normalize_float_key, calculate_turn_over
from alphamind.analysis.perfanalysis import aggregate_attribution
from alphamind.analysis.riskanalysis import risk_analysis
from alphamind.data.arrow import (
    TableInput,
    _as_table,
    as_arrow,
    as_arrow_array,
    column_values,
    to_numpy,
    validate_unique_keys,
    with_column,
)
from alphamind.data.intraday import _intraday_column
from alphamind.data.point_in_time import _market_days
from alphamind.model.validation import _count, _time

_KEYS = ["trade_date", "code"]
_PATH_KEYS = ("trial_id", "path_id")
_DATE = pa.timestamp("us", tz="UTC")
_TurnoverBasis = Literal["snapshot", "drifted"]
_PERIOD_SCHEMA = pa.schema(
    [
        ("trade_date", _DATE),
        ("period_end", _DATE),
        ("net_return", pa.float64()),
        ("log_return", pa.float64()),
        ("nav", pa.float64()),
        ("turn_over", pa.float64()),
        ("transaction_cost", pa.float64()),
    ]
)


def _require_columns(table, names, source):
    for name in names:
        if table.schema.get_field_index(name) < 0:
            raise ValueError(f"{source} requires exactly one {name} column")


def _schedule(schedule, days):
    table = as_arrow(schedule).sort_by("trade_date")
    validate_unique_keys(table, ["trade_date"], "Schedule")
    if not table.num_rows or not table["trade_date"].equals(days):
        raise ValueError("Schedule must match decision dates exactly")
    ends = pc.cast(table["period_end"], _DATE)
    dates = table["trade_date"]
    if ends.null_count or pc.any(pc.less_equal(ends, dates)).as_py():
        raise ValueError("period_end must be after trade_date")
    previous = ends.slice(0, len(ends) - 1)
    if "period_start" in table.column_names:
        starts = pc.cast(table["period_start"], _DATE)
        if (
            starts.null_count
            or pc.any(pc.or_(pc.less_equal(starts, dates), pc.greater(starts, ends))).as_py()
        ):
            raise ValueError("period_start must follow trade_date and be no later than period_end")
        if pc.any(pc.greater_equal(previous, starts.slice(1))).as_py():
            raise ValueError("Cannot compound overlapping return windows")
        return pa.table({"trade_date": dates, "period_start": starts, "period_end": ends})
    if pc.any(pc.greater(previous, dates.slice(1))).as_py():
        raise ValueError("Cannot compound overlapping return windows")
    return pa.table({"trade_date": dates, "period_end": ends})


def _ledger(schedule, gross, turnover, leverage, bps, benchmark=None, *, charged=None):
    rate = float(bps) / 10000
    if rate < 0 or not np.isfinite(rate) or np.any(turnover < 0) or np.any(leverage < 0):
        raise ValueError("Costs, turnover and gross leverage must be finite and nonnegative")
    cost = turnover * rate if charged is None else charged
    if np.any(cost < 0) or not np.isfinite(cost).all():
        raise ValueError("Trading fees must be finite and nonnegative")
    net = gross - cost
    nav = np.cumprod(1.0 + net)
    if not np.isfinite([nav, net, leverage]).all() or (nav <= 0).any():
        raise ValueError("Portfolio NAV must remain finite and positive")
    columns = {
        "gross_return": gross,
        "turn_over": turnover,
        "transaction_cost": cost,
        "net_return": net,
        "log_return": np.log1p(net),
        "nav": nav,
        "leverage": leverage,
    }
    if benchmark is not None:
        columns.update(benchmark_return=benchmark, excess_return=net - leverage * benchmark)
    for name, values in columns.items():
        schedule = schedule.append_column(name, pa.array(values))
    return schedule


def return_report(
    performance, *, source, transaction_cost_bps=0.0, schedule=None, diagnostics=None
):
    """Adapt ranked or SQL log returns, or retain already-net intraday returns."""
    table = as_arrow(performance)
    if diagnostics is not None and source != "strategy":
        raise ValueError("Only strategy reports support rebalance diagnostics")
    if source == "intraday":
        if transaction_cost_bps:
            raise ValueError("Intraday returns already include fees")
        validate_unique_keys(table, ["timestamp"], "Intraday")
        table = table.sort_by("timestamp")
        net = column_values(table, "return")
        nav = column_values(table, "nav")
        if (
            not np.isfinite(nav).all()
            or (nav <= 0).any()
            or not np.allclose(np.cumprod(1.0 + net), nav, rtol=1e-9, atol=1e-12)
        ):
            raise ValueError("Intraday NAV does not match net returns")
        return table.rename_columns(
            ["net_return" if name == "return" else name for name in table.column_names]
        ).append_column("log_return", pa.array(np.log1p(net)))
    table = table.sort_by("trade_date")
    validate_unique_keys(table, ["trade_date"], "Performance")
    if source == "rank":
        gross = np.expm1(column_values(table, "return"))
        charged = None
        cost_fields = {"gross_return", "transaction_cost"}
        if cost_fields.intersection(table.column_names):
            if not cost_fields.issubset(table.column_names):
                raise ValueError("Rank reports require gross_return and transaction_cost together")
            if transaction_cost_bps:
                raise ValueError("Rank returns already include fees")
            charged = column_values(table, "transaction_cost")
            reported_net = gross
            gross = np.expm1(column_values(table, "gross_return"))
            if not np.allclose(gross - charged, reported_net, rtol=1e-10, atol=1e-12):
                raise ValueError("Rank fees do not reconcile to the reported net return")
        return _ledger(
            _schedule(table, table["trade_date"]),
            gross,
            column_values(table, "turn_over"),
            np.ones(table.num_rows),
            transaction_cost_bps,
            charged=charged,
        )
    if source != "strategy" or schedule is None:
        raise ValueError("Use rank, intraday or strategy with a realized schedule")
    if table.num_rows < 2 or any(
        table[name][0].as_py() != 0 for name in ("returns", "turn_over", "leverage")
    ):
        raise ValueError("Expected the initial zero row in strategy performance")
    windows = _schedule(schedule, table["trade_date"].slice(0, table.num_rows - 1))
    realized = table.slice(1)
    if diagnostics is not None:
        details = as_arrow(diagnostics).sort_by("trade_date")
        validate_unique_keys(details, ["trade_date"], "Strategy diagnostics")
        if not details["trade_date"].equals(windows["trade_date"]) or not details[
            "turn_over"
        ].equals(realized["turn_over"]):
            raise ValueError("Strategy diagnostics must match decision dates and turnover")
        for name in details.column_names:
            if name not in ("trade_date", "turn_over"):
                windows = windows.append_column(name, details[name])
    return _ledger(
        windows,
        np.expm1(column_values(realized, "returns")),
        column_values(realized, "turn_over"),
        column_values(realized, "leverage"),
        transaction_cost_bps,
        np.expm1(column_values(realized, "benchmark_returns")),
    )


def _report_panel(table, source, fields):
    _require_columns(table, fields, source)
    columns = {}
    for name in fields:
        field = f"{source}.{name}"
        # Check open_nav after matching fills so errors identify the first execution.
        if table[name].null_count and name not in ("signal_timestamp", "open_nav"):
            raise ValueError(f"{field} contains nulls")
        try:
            if name in ("trade_date", "period_end"):
                columns[name] = _market_days(table[name], field).cast(_DATE)
            else:
                columns[name] = _intraday_column(
                    table, source, name, check_finite=name != "open_nav"
                )
        except pa.ArrowException as exc:
            raise ValueError(f"Invalid {field}: {exc}") from exc
    return pa.table(columns)


def _bar_amounts(bars, fills):
    validate_unique_keys(fills, ["timestamp", "code"], "Fills")
    indices = pc.index_in(fills["timestamp"], value_set=bars["timestamp"])
    if indices.null_count:
        raise ValueError("Every fill timestamp must match a performance timestamp")
    bar = indices.to_numpy()
    if "signal_timestamp" in fills.column_names:
        signals = fills["signal_timestamp"]
        if (
            np.any(bar == 0)
            or not signals.equals(bars["signal_timestamp"].take(bar))
            or not signals.equals(bars["timestamp"].take(bar - 1))
        ):
            raise ValueError("Fill signal_timestamp must match the preceding bar and its signal")

    amounts = column_values(fills, "notional_delta")
    fees = column_values(fills, "fee")
    if np.any(amounts == 0) or np.any(fees < 0):
        raise ValueError("Fills require nonzero notional_delta and nonnegative fee")
    if "quantity_delta" in fills.column_names:
        prices = column_values(fills, "fill_price")
        if np.any(prices <= 0) or not np.allclose(
            prices * column_values(fills, "quantity_delta"), amounts, rtol=1e-9, atol=1e-12
        ):
            raise ValueError("Positive fill_price times quantity_delta must match notional_delta")

    opening = np.ones(len(bars))
    traded, charged = np.zeros((2, len(bars)))
    if len(bar):
        nav = column_values(fills, "open_nav")
        first = bar.min()
        if np.any(nav[bar == first] != 1.0):
            timestamp = bars["timestamp"][int(first)]
            raise ValueError(f"First fills must have open_nav equal to 1 at {timestamp}")
        opening[bar] = nav
        if not np.isfinite(nav).all() or np.any(nav <= 0) or np.any(opening[bar] != nav):
            raise ValueError("Fills at each timestamp must share the same positive open_nav")

        # Sequential accumulation can cross the reconciliation tolerance in a large basket.
        order = np.argsort(bar, kind="stable")
        counts = np.bincount(bar)
        stops = np.cumsum(counts)
        for i in np.flatnonzero(counts):
            rows = order[stops[i] - counts[i] : stops[i]]
            try:
                traded[i] = math.fsum(np.abs(amounts[rows]))
                charged[i] = math.fsum(fees[rows])
            except OverflowError as exc:
                raise ValueError("Bar notional_delta and fee totals must be finite") from exc

    turnover = column_values(bars, "turn_over")
    cost = column_values(bars, "transaction_cost")
    # An arbitrarily small nonzero trade still has a fill. Only ratios use a tolerance.
    if not np.array_equal(traded > 0, turnover > 0) or not np.allclose(
        traded / opening, turnover, rtol=0, atol=1e-12
    ):
        raise ValueError("Bar turn_over must reconcile to its fills")
    if np.any(cost[traded == 0] != 0) or not np.allclose(
        charged / opening, cost, rtol=0, atol=1e-12
    ):
        raise ValueError("Bar transaction_cost must reconcile to its fills")
    return traded, charged


def intraday_period_report(
    performance: TableInput,
    fills: TableInput,
    periods: TableInput,
    *,
    bars: Optional[TableInput] = None,
    closing_positions: Optional[TableInput] = None,
) -> pa.Table:
    """Aggregate one complete intraday replay using an explicit execution-bar calendar.

    Map every timestamp to a trade_date and period_end. Net returns already include fees.
    Sum absolute trade amounts and fees relative to each period's starting NAV. The first
    execution opens with one unit of cash. Supply bars and closing_positions together
    to verify execution prices, closing leverage and opening valuations across gaps.
    """
    if (bars is None) != (closing_positions is None):
        raise ValueError("Supply bars and closing_positions together")
    performance, fills, periods = map(_as_table, (performance, fills, periods))
    bar_fields = ["timestamp", "return", "nav", "turn_over", "transaction_cost"]
    fill_fields = ["timestamp", "code", "notional_delta", "open_nav", "fee"]
    if "signal_timestamp" in performance.column_names and "signal_timestamp" in fills.column_names:
        bar_fields.append("signal_timestamp")
        fill_fields.append("signal_timestamp")
    if {"fill_price", "quantity_delta"}.issubset(fills.column_names):
        fill_fields.extend(["fill_price", "quantity_delta"])
    elif bars is not None and "fill_price" in fills.column_names:
        fill_fields.append("fill_price")
    if bars is not None:
        bar_fields.append("leverage")
    performance = _report_panel(performance, "performance", bar_fields)
    fills = _report_panel(fills, "fills", fill_fields)
    periods = _report_panel(periods, "periods", ["timestamp", "trade_date", "period_end"])
    if pc.any(pc.less_equal(performance["return"], -1.0)).as_py():
        raise ValueError("Each bar return must be greater than -1")
    for name in ("turn_over", "transaction_cost"):
        if pc.any(pc.less(performance[name], 0.0)).as_py():
            raise ValueError(f"Bar {name} must be nonnegative")
    performance = return_report(performance, source="intraday")
    periods = periods.sort_by("timestamp")
    if not performance["timestamp"].equals(periods["timestamp"]):
        raise ValueError("Periods must match every performance timestamp exactly once")
    if bars is not None:
        positions = _report_panel(
            _as_table(closing_positions), "closing_positions", ["timestamp", "code", "weight"]
        )
        check_opening_nav(performance, fills, bars, positions)
    traded, charged = _bar_amounts(performance, fills)
    if not len(performance):
        return _PERIOD_SCHEMA.empty_table()

    # A change to either date starts a new window. Repeated or reversed trade dates
    # then fail the same schedule checks used by daily reports.
    days = column_values(periods, "trade_date")
    ends = column_values(periods, "period_end")
    changes = (days[1:] != days[:-1]) | (ends[1:] != ends[:-1])
    starts = np.flatnonzero(np.r_[True, changes])
    windows = periods.select(["trade_date", "period_end"]).take(starts)
    windows = _schedule(windows, windows["trade_date"])
    nav = column_values(performance, "nav")[np.r_[starts[1:], len(performance)] - 1]
    opening = np.r_[1.0, nav[:-1]]
    growth = nav / opening
    return pa.Table.from_arrays(
        [
            windows["trade_date"],
            windows["period_end"],
            growth - 1.0,
            np.log(growth),
            nav,
            np.add.reduceat(traded, starts) / opening,
            np.add.reduceat(charged, starts) / opening,
        ],
        schema=_PERIOD_SCHEMA,
    )


def _portfolio_key(original, name, source, drifted, *, clocked):
    column = _normalize_float_key(original)
    if not drifted and column is original:
        return column
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    if clocked and pa.types.is_decimal(column.type) and column.type.bit_width < 128:
        # Arrow's sort and dictionary encoding kernels require at least decimal128.
        column = column.cast(pa.decimal128(column.type.precision, column.type.scale))
    if pa.types.is_large_string(column.type) or (
        clocked and (pa.types.is_binary(column.type) or pa.types.is_large_binary(column.type))
    ):
        # Match the UTF-8 type used by as_arrow for plain strings.
        column = column.cast(pa.string())
    if column.null_count:
        raise ValueError(f"{source} has a null key in {name}")
    if drifted and pa.types.is_floating(column.type) and pc.any(pc.is_nan(column)).as_py():
        raise ValueError(f"{source} has a NaN key in {name}")
    if pa.types.is_string(column.type) and pc.any(pc.equal(column, "")).as_py():
        raise ValueError(f"{source} has an empty key in {name}")
    return column


def _portfolio_panel(table, source, drifted, fields=(), ids=(), *, clocked):
    """Validate and align keys by value without changing the source table."""
    if drifted:
        _require_columns(table, [*ids, *_KEYS, *fields], source)
    for name in (*ids, "code"):
        original = table[name]
        column = _portfolio_key(original, name, source, drifted, clocked=clocked)
        if column is not original:
            table = table.set_column(table.schema.get_field_index(name), name, column)
    # Assuming UTC on a naive timestamp retains its input unit. Align at the
    # schedule's precision for joins, then restore the decision type on output.
    dates = table["trade_date"]
    if drifted and dates.type != _DATE:
        table = table.set_column(
            table.schema.get_field_index("trade_date"), "trade_date", dates.cast(_DATE)
        )
    validate_unique_keys(table, [*ids, *_KEYS], source)
    return table


def _checked_key(table, name):
    # Preserve Decimal identifiers exactly, but keep the usual Arrow
    # normalization of plain binary and large UTF-8 identifiers to string.
    key = table[name]
    if pa.types.is_decimal(key.type):
        return key
    return as_arrow(table.select([name]))[name]


def _single_path(table, source):
    path = {}
    for name in _PATH_KEYS:
        if name in table.column_names:
            _require_columns(table, [name], source)
            keys = pc.unique(_portfolio_key(table[name], name, source, True, clocked=True))
            if len(keys) != 1:
                raise ValueError(f"{source} must have a single {name}")
            path[name] = keys[0].as_py()
    return path


def _raw_clocks(positions, returns, basis, name):
    if basis != "drifted" or not isinstance(name, str) or not name.strip():
        raise ValueError("return_available_at_col requires a nonblank name and drifted turnover")
    for table, field in [(positions, "decision_at"), (returns, name)]:
        _require_columns(table, [field], "Return availability")
        dtype = table[field].type
        if not pa.types.is_timestamp(dtype) or not dtype.tz:
            raise ValueError(f"{field} must be a timezone-aware Arrow timestamp")
    return returns[name]


def _checked_panel(raw, source, fields):
    # Project before as_arrow, which can round decimal IDs and cast an entire
    # publication column named e.g. release_date before ranking or alignment.
    _require_columns(raw, [*_KEYS, *fields], source)
    values = as_arrow(raw.select(["trade_date", *fields]))
    return values.add_column(1, "code", _checked_key(raw, "code"))


def _clock_text(value):
    if not value.is_valid:
        return "null"
    try:
        return str(value)
    except OverflowError:
        # Arrow microseconds can represent instants outside Python's datetime range.
        return f"{value.value} ({value.type})"


def _checked_instants(values, rows, path, field, cutoffs=None):
    def invalid(i, value):
        suffix = "" if cutoffs is None else f", cutoff {cutoffs[i]}"
        return ValueError(
            f"Path {path or 'default'}, {rows['trade_date'][i]}, code {rows['code'][i]}: "
            f"invalid {field} {value}{suffix}"
        )

    try:
        times = values.cast(_DATE)
    except pa.ArrowInvalid:
        # Identify the offending source row only on a failed lossless cast.
        for i, value in enumerate(values):
            try:
                value.cast(_DATE)
            except pa.ArrowInvalid as exc:
                raise invalid(
                    i,
                    f"{value.value} ({values.type}) cannot be converted to UTC microseconds losslessly",
                ) from exc
        raise
    if cutoffs is None:
        valid = pc.equal(pc.floor_temporal(times, unit="day"), rows["trade_date"])
    else:
        valid = pc.less(times, cutoffs)
    bad = pc.index(pc.fill_null(valid, False), False).as_py()
    if bad != -1:
        raise invalid(bad, _clock_text(times[bad]))
    return times


class _ReturnClock(NamedTuple):
    path: dict
    name: str
    releases: pa.ChunkedArray
    cutoffs: pa.ChunkedArray

    @classmethod
    def from_panel(cls, panel, path, name, releases):
        decisions = _checked_instants(panel["decision_at"], panel, path, "decision_at")
        days = panel.select(["trade_date"]).append_column("decision_at", decisions)
        daily = days.group_by("trade_date").aggregate([("decision_at", "min")])
        return cls(path, name, releases, daily.sort_by("trade_date")["decision_at_min"])

    def check(self, rows, held, windows, last):
        active = rows.slice(0, last).filter(held[:last])
        if not len(active):
            return
        index = pc.index_in(active["trade_date"], value_set=windows["trade_date"])
        cutoffs = self.cutoffs.slice(1).take(index)
        releases = self.releases.take(active["_return_row"])
        times = _checked_instants(releases, active, self.path, self.name, cutoffs)
        ends = windows["period_end"].take(index)
        early = pc.index(pc.less(times, ends), True).as_py()
        if early != -1:
            raise ValueError(
                f"Path {self.path or 'default'}, {active['trade_date'][early]}, code {active['code'][early]}: "
                f"{self.name} {_clock_text(times[early])} precedes period_end {ends[early]}, "
                f"cutoff {cutoffs[early]}"
            )


def _align_float_codes(left, right):
    """Widen only the float32 side of a mixed-precision join, after key validation."""

    def widen(table):
        code = table["code"].cast(pa.float64())
        return table.set_column(table.schema.get_field_index("code"), "code", code)

    a, b = left["code"].type, right["code"].type
    if a == pa.float32() and b == pa.float64():
        left = widen(left)
    elif a == pa.float64() and b == pa.float32():
        right = widen(right)
    return left, right


def _cast_key(column, dtype):
    if pa.types.is_float16(dtype):
        return pa.array(column.to_numpy().astype(np.float16))
    return column.cast(dtype)


def _dictionary_key(column, dtype):
    # After sorting, a single chunk can contain more distinct keys than any input batch.
    index = dtype.index_type
    capacity = 1 << (index.bit_width - int(pa.types.is_signed_integer(index)))

    def restore(encoded):
        return pa.DictionaryArray.from_arrays(
            encoded.indices.cast(index),
            _cast_key(encoded.dictionary, dtype.value_type),
            ordered=dtype.ordered,
        )

    chunks = []
    for chunk in column.chunks:
        encoded = pc.dictionary_encode(chunk)
        if len(encoded.dictionary) <= capacity:
            chunks.append(restore(encoded))
        else:
            for start in range(0, len(chunk), capacity):
                chunks.append(restore(pc.dictionary_encode(chunk.slice(start, capacity))))
    return pa.chunked_array(chunks, type=dtype)


def _restore_drift_keys(report, schema, ids=()):
    for name, keys in (("performance", ["trade_date"]), ("positions", _KEYS)):
        table = report[name]
        for key in (*keys, *ids):
            dtype = schema.field(key).type
            column = table[key]
            if column.type != dtype:
                if pa.types.is_dictionary(dtype):
                    column = _dictionary_key(column, dtype)
                else:
                    column = _cast_key(column, dtype)
                table = table.set_column(table.schema.get_field_index(key), key, column)
        report[name] = table


def _check_drift_windows(windows, rows, held):
    ends = windows["period_end"]
    dates = windows["trade_date"]
    if pc.any(pc.not_equal(ends.slice(0, len(ends) - 1), dates.slice(1))).as_py():
        raise ValueError("Drifted turnover requires period_end to equal the next trade_date")
    if "label_start" not in rows.column_names:
        return
    observations = rows.select(["trade_date", "label_start"])
    if held is not None:
        observations = observations.filter(held)
    starts = observations["label_start"]
    days = observations["trade_date"]
    if (
        starts.null_count
        or pc.any(pc.less_equal(starts, days)).as_py()
        or pc.any(pc.greater(starts, pc.take(ends, pc.index_in(days, value_set=dates)))).as_py()
    ):
        raise ValueError("label_start must follow trade_date and be no later than period_end")
    counts = observations.group_by("trade_date").aggregate([("label_start", "count_distinct")])
    if pc.any(pc.greater(counts["label_start_count_distinct"], 1)).as_py():
        raise ValueError("Held and regression rows must agree on label_start per trade_date")


def _drifted_turnover(rows, offsets, weights, log_returns, gross, bps):
    try:
        bps = float(bps)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("transaction_cost_bps must be finite and nonnegative") from exc
    if bps < 0 or not np.isfinite(bps):
        raise ValueError("transaction_cost_bps must be finite and nonnegative")
    rate = bps / 10000
    codes = pc.dictionary_encode(as_arrow_array(rows["code"]))
    indices = codes.indices.to_numpy()
    before = np.zeros(len(codes.dictionary))
    previous = indices[:0]
    turnover = np.empty(len(offsets))
    closing = weights * np.exp(np.where(weights != 0, log_returns, 0.0))
    for i, (start, stop) in enumerate(zip(offsets, np.r_[offsets[1:], len(rows)])):
        current = indices[start:stop]
        traded = np.abs(weights[start:stop] - before[current]).sum()
        # Clear matched codes before counting sales of names absent from the new target.
        before[current] = 0.0
        turnover[i] = traded + np.abs(before[previous]).sum()
        before[previous] = 0.0
        cost = turnover[i] * rate
        growth = 1.0 + (gross[i] - cost)
        if cost >= 1.0 or not 0 < growth < np.inf:
            raise ValueError("Portfolio NAV must remain finite and positive after fees and returns")
        # Fees reduce cash and hence the denominator, leaving security values unchanged.
        before[current] = closing[start:stop] / growth
        previous = current
    return turnover


def portfolio_report(
    positions: TableInput,
    returns: Optional[TableInput] = None,
    *,
    transaction_cost_bps: float = 0.0,
    schedule: Optional[TableInput] = None,
    risk_table: Optional[TableInput] = None,
    turnover_basis: _TurnoverBasis = "snapshot",
    return_available_at_col: Optional[str] = None,
) -> dict[str, pa.Table]:
    """Reconcile executed weight snapshots against security log returns and optional risks.

    Snapshot turnover compares successive targets. Drifted turnover carries each security
    through its realized return and accounts for fees paid out of cash. Supply complete
    returns known at each next decision and contiguous periods without a delayed start.
    For drifted turnover, name a return publication column to check held returns
    against the earliest decision_at in the next complete cross-section.
    """
    if turnover_basis not in ("snapshot", "drifted"):
        raise ValueError("turnover_basis must be 'snapshot' or 'drifted'")
    clock = None
    if return_available_at_col is None:
        original = as_arrow(positions)
        returns = original if returns is None else as_arrow(returns)
    else:
        raw = _as_table(positions)
        outcomes = raw if returns is None else _as_table(returns)
        releases = _raw_clocks(raw, outcomes, turnover_basis, return_available_at_col)
        path = _single_path(raw, "Holdings")
        if returns is not None:
            for key, value in _single_path(outcomes, "Returns").items():
                if key in path and path[key] != value:
                    raise ValueError(f"Conflicting {key}: Holdings {path[key]}, Returns {value}")
                path[key] = value
        original = _checked_panel(raw, "Holdings", ["weight", "decision_at"])
        fields = ["dx"] + [
            k for k in ("label_start", "label_end_date") if k in outcomes.column_names
        ]
        returns = _checked_panel(outcomes, "Returns", fields)
        returns = returns.append_column("_return_row", pa.array(np.arange(len(returns))))
        clock = _ReturnClock.from_panel(original, path, return_available_at_col, releases)
    return _portfolio_report(
        original,
        returns,
        turnover_basis,
        transaction_cost_bps,
        clock,
        schedule=schedule,
        risk_table=risk_table,
    )


def _portfolio_report(
    original,
    returns,
    turnover_basis,
    transaction_cost_bps,
    clock,
    *,
    schedule=None,
    risk_table=None,
):
    drifted = turnover_basis == "drifted"
    fields = ["dx"] + [k for k in ("label_start", "label_end_date") if k in returns.column_names]
    positions = _portfolio_panel(
        original, "Holdings", drifted, ["weight"], clocked=clock is not None
    )
    returns = _portfolio_panel(returns, "Returns", drifted, fields, clocked=clock is not None)
    positions, returns = _align_float_codes(positions, returns)
    if drifted and schedule is not None:
        schedule = as_arrow(schedule)
        _require_columns(schedule, ["trade_date", "period_end"], "Schedule")
        if "period_start" in schedule.column_names:
            raise ValueError("Drifted turnover does not support a delayed period_start")
    if "label_start" in fields:
        start = _time(returns, "label_start")
        if clock is None:
            returns = with_column(returns, "label_start", start)
        else:
            # with_column would normalize the already aligned security keys again.
            returns = returns.set_column(
                returns.schema.get_field_index("label_start"), "label_start", start
            )
    # Arrow joins cannot carry an inferred null column on a fully cash path.
    null_dx = pa.types.is_null(returns["dx"].type)
    selected = fields[1:] if null_dx else fields
    if clock is not None:
        selected = [*selected, "_return_row"]
    holdings = positions.select(_KEYS + ["weight"])
    if not drifted and pa.types.is_floating(positions["code"].type):
        # Preserve the caller's snapshot code (including the zero sign) through sorting.
        holdings = holdings.append_column("_snapshot_code", original["code"])
    rows = holdings.join(returns.select(_KEYS + selected), keys=_KEYS, join_type="left outer")
    if null_dx:
        rows = rows.add_column(3, "dx", pa.nulls(len(rows)))
    rows = rows.sort_by([("trade_date", "ascending"), ("code", "ascending")])
    weights = column_values(rows, "weight").astype(float)
    if not len(weights) or not np.isfinite(weights).all():
        raise ValueError("Holdings must contain finite weights")
    held = weights != 0
    log_returns = column_values(rows, "dx").astype(float)
    values = np.expm1(np.where(np.isfinite(log_returns), log_returns, np.nan))
    invalid = np.flatnonzero(held & ~np.isfinite(values))
    if invalid.size:
        raise ValueError(
            f"Missing return for {rows.select(_KEYS).slice(int(invalid[0]), 1).to_pylist()[0]}"
        )
    contributions = np.where(held, values, 0.0) * weights
    rows = rows.append_column("contribution", pa.array(contributions))
    _, offsets = np.unique(column_values(rows, "trade_date"), return_index=True)
    dates = rows["trade_date"].take(pa.array(offsets))
    if schedule is None:
        if "label_end_date" not in fields:
            raise ValueError("Provide a schedule or label_end_date")
        # Only use unheld ends for dates fully in cash.
        by_date = rows.select(["trade_date", "label_end_date"]).append_column(
            "held_end", pc.if_else(held, rows["label_end_date"], None)
        )
        ends = by_date.group_by("trade_date").aggregate(
            [("held_end", "max"), ("label_end_date", "max")]
        )
        schedule = pa.table(
            {
                "trade_date": ends["trade_date"],
                "period_end": pc.coalesce(ends["held_end_max"], ends["label_end_date_max"]),
            }
        )
    windows = _schedule(schedule, dates)
    for label, field in (("label_start", "period_start"), ("label_end_date", "period_end")):
        if label not in fields or field not in windows.column_names:
            continue
        expected = pc.take(windows[field], pc.index_in(rows["trade_date"], value_set=dates))
        matches = pc.fill_null(pc.equal(expected, rows[label]), False)
        if risk_table is None:
            matches = pc.or_(matches, ~held)
        if not pc.all(matches).as_py():
            raise ValueError(f"Held and regression {label} values must match {field}")
    gross = np.add.reduceat(contributions, offsets)
    if drifted:
        _check_drift_windows(windows, rows, held if risk_table is None else None)
        if clock is not None:
            clock.check(rows, held, windows, offsets[-1])
            rows = rows.drop(["_return_row"])
        turnover = _drifted_turnover(
            rows, offsets, weights, log_returns, gross, transaction_cost_bps
        )
    else:
        turnover = column_values(calculate_turn_over(rows.select(_KEYS + ["weight"])), "weight")
    performance = _ledger(
        windows,
        gross,
        turnover,
        np.add.reduceat(np.abs(weights), offsets),
        transaction_cost_bps,
    )
    result = {"performance": performance, "positions": rows}
    if drifted:
        _restore_drift_keys(result, original.schema)
    elif "_snapshot_code" in rows.column_names:
        result["positions"] = rows.set_column(1, "code", rows["_snapshot_code"]).drop(
            ["_snapshot_code"]
        )
    if risk_table is None:
        return result
    if clock is None:
        risks = as_arrow(risk_table)
    else:
        raw = _as_table(risk_table)
        risks = _checked_panel(raw, "Risks", [c for c in raw.column_names if c not in _KEYS])
    risks = _portfolio_panel(risks, "Risks", drifted, clocked=clock is not None)
    rows, risks = _align_float_codes(rows, risks)
    factors = [c for c in risks.column_names if c not in _KEYS]
    if not factors or set(factors) & {"fees", "idiosyncratic"}:
        raise ValueError("Provide named risk columns distinct from attribution components")
    if not np.isfinite(values).all():
        raise ValueError("Risk estimation requires returns on the complete regression universe")
    risks = rows.select(_KEYS).join(risks, keys=_KEYS, join_type="inner")
    decimal_codes = clock is not None and pa.types.is_decimal(rows["code"].type)
    if decimal_codes:
        # risk_analysis normalizes Decimal columns to float64. Use exact text
        # after matching on Decimal and restore the original keys on output.
        rows = rows.set_column(1, "code", rows["code"].cast(pa.string()))
        risks = risks.set_column(1, "code", risks["code"].cast(pa.string()))
    if not np.isfinite(to_numpy(risks, factors, dtype=float)).all():
        raise ValueError("Risk exposures must be finite")
    security, exposures, coefficients = risk_analysis(
        rows.select(_KEYS + ["weight"]),
        rows.select(_KEYS).append_column("return", pa.array(values)),
        risks,
        return_factor_returns=True,
    )
    attribution = aggregate_attribution(security).append_column(
        "fees", pc.negate(performance["transaction_cost"])
    )
    total = to_numpy(attribution, ["idiosyncratic"] + factors + ["fees"]).sum(axis=1)
    if not np.allclose(total, column_values(performance, "net_return"), rtol=1e-9, atol=1e-12):
        raise ValueError("Attribution does not reconcile to net returns")
    if decimal_codes or pa.types.is_floating(rows["code"].type):
        security = security.set_column(1, "code", result["positions"]["code"])
    result.update(
        security=security, exposures=exposures, factor_returns=coefficients, attribution=attribution
    )
    return result


def replay_predictions(
    predictions: TableInput,
    *,
    top_n: int,
    transaction_cost_bps: float = 0.0,
    turnover_basis: _TurnoverBasis = "snapshot",
    return_available_at_col: Optional[str] = None,
) -> dict[str, pa.Table]:
    """Rank before observing returns and replay each trial/path across fold boundaries.

    Use turnover_basis="drifted" to rebalance from the prior realized holdings.
    With return_available_at_col, every prediction contributes to its day's
    decision cutoff, even when its score cannot enter the portfolio.
    """
    top_n = _count(top_n, "top_n")
    table = as_arrow(predictions) if return_available_at_col is None else _as_table(predictions)
    ids = [name for name in _PATH_KEYS if name in table.column_names]
    drifted = turnover_basis == "drifted"
    fields = ["prediction", "dx", "label_end_date"]
    if "label_start" in table.column_names:
        fields.append("label_start")
    if return_available_at_col is not None:
        releases = _raw_clocks(table, table, turnover_basis, return_available_at_col)
        _require_columns(table, ids, "Predictions")
        fields.append("decision_at")
        raw = table
        table = _checked_panel(raw, "Predictions", fields)
        for key in ids:
            table = table.append_column(key, _checked_key(raw, key))
        table = table.append_column("_return_row", pa.array(np.arange(len(table))))
        fields.append("_return_row")
    # Snapshot ranking retains the original values, including the first path ID's zero sign.
    checked = _portfolio_panel(
        table, "Predictions", drifted, fields, ids, clocked=return_available_at_col is not None
    )
    if drifted:
        key_schema = table.schema
        table = checked.select(ids + _KEYS + fields)
    if not table.num_rows:
        raise ValueError("Ranking requires predictions")
    order = [(name, "ascending") for name in ids + ["trade_date"]]
    table = table.sort_by(order + [("prediction", "descending"), ("code", "ascending")])
    breaks = np.zeros(table.num_rows - 1, dtype=bool)
    for name in ids:
        column = column_values(table, name)
        breaks |= column[1:] != column[:-1]
    pieces = {"performance": [], "positions": []}
    for indices in np.split(np.arange(table.num_rows), np.flatnonzero(breaks) + 1):
        path = table.slice(int(indices[0]), len(indices))
        clock = None
        if return_available_at_col is not None:
            keys = {key: path[key][0].as_py() for key in ids}
            clock = _ReturnClock.from_panel(path, keys, return_available_at_col, releases)
        dates = pc.unique(path["trade_date"])
        candidates = path.filter(pc.is_finite(path["prediction"]))
        _, eligible = np.unique(column_values(candidates, "trade_date"), return_counts=True)
        if len(eligible) != len(dates) or np.any(eligible < top_n):
            raise ValueError("Fewer than top_n finite scores on a decision date")
        first = np.cumsum(eligible) - eligible
        selected = np.arange(len(candidates)) - np.repeat(first, eligible) < top_n
        holdings = candidates.filter(pa.array(selected)).append_column(
            "weight", pa.repeat(1.0 / top_n, len(eligible) * top_n)
        )
        if clock is None:
            report = portfolio_report(
                holdings, transaction_cost_bps=transaction_cost_bps, turnover_basis=turnover_basis
            )
        else:
            report = _portfolio_report(
                holdings, holdings, turnover_basis, transaction_cost_bps, clock
            )
        for name, rows in report.items():
            for key in ids:
                rows = rows.append_column(key, pa.repeat(path[key][0], rows.num_rows))
            pieces[name].append(rows)
    result = {name: pa.concat_tables(rows) for name, rows in pieces.items()}
    if drifted:
        _restore_drift_keys(result, key_schema, ids)
    return result

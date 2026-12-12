from __future__ import annotations

from typing import Literal, Union, overload

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import TableInput, as_arrow_array, column_values
from alphamind.data.intraday import KEYS, TIMESTAMP, prepare_intraday_bars, prepare_intraday_targets

_Replay = tuple[pa.Table, pa.Table]
_ReplayWithFills = tuple[pa.Table, pa.Table, pa.Table]
_FILL_SCHEMA = pa.schema(
    [
        ("timestamp", TIMESTAMP),
        ("signal_timestamp", TIMESTAMP),
        ("code", pa.string()),
        ("fill_price", pa.float64()),
        ("quantity_delta", pa.float64()),
        ("notional_delta", pa.float64()),
        ("open_nav", pa.float64()),
        ("fee", pa.float64()),
    ]
)


def _section_offsets(timestamps: np.ndarray) -> np.ndarray:
    boundaries = np.flatnonzero(timestamps[1:] != timestamps[:-1]) + 1
    if timestamps.size:
        boundaries = np.insert(boundaries, 0, 0)
    return np.append(boundaries, timestamps.size)


def _quote_rows(codes: np.ndarray, requested: np.ndarray, timestamp: np.datetime64) -> np.ndarray:
    rows = np.searchsorted(codes, requested)
    if np.any(rows == codes.size) or np.any(codes[rows] != requested):
        raise ValueError(f"Missing prices for held or targeted codes at {timestamp} UTC")
    return rows


def _check_nav(nav: float, timestamp: np.datetime64) -> None:
    if not np.isfinite(nav) or nav <= 0.0:
        raise ValueError(f"Portfolio NAV must remain finite and positive at {timestamp} UTC")


def _check_return_fills(value):
    if not isinstance(value, bool):
        raise ValueError("return_fills must be a bool")


def _fill_table(bars: pa.Table, trades, fee_rate: float) -> pa.Table:
    if not trades:
        return _FILL_SCHEMA.empty_table()
    rows, signals, amounts, navs = zip(*trades)
    counts = [len(indices) for indices in rows]
    quotes = bars.take(np.concatenate(rows))
    notionals = np.concatenate(amounts)
    return pa.Table.from_arrays(
        [
            quotes["timestamp"],
            np.repeat(signals, counts),
            quotes["code"],
            quotes["open"],
            pc.divide(notionals, quotes["open"]),
            notionals,
            np.repeat(navs, counts),
            np.abs(notionals) * fee_rate,
        ],
        schema=_FILL_SCHEMA,
    )


@overload
def run_intraday_backtest(
    bars: TableInput,
    targets: TableInput,
    *,
    transaction_cost_bps: float = 0.0,
    return_fills: Literal[False] = False,
) -> _Replay: ...


@overload
def run_intraday_backtest(
    bars: TableInput,
    targets: TableInput,
    *,
    transaction_cost_bps: float = 0.0,
    return_fills: Literal[True],
) -> _ReplayWithFills: ...


@overload
def run_intraday_backtest(
    bars: TableInput,
    targets: TableInput,
    *,
    transaction_cost_bps: float = 0.0,
    return_fills: bool,
) -> Union[_Replay, _ReplayWithFills]: ...


def run_intraday_backtest(
    bars: TableInput,
    targets: TableInput,
    *,
    transaction_cost_bps: float = 0.0,
    return_fills: bool = False,
) -> Union[_Replay, _ReplayWithFills]:
    """Fill close-time portfolio targets at the next supplied bar's open.

    Bars require ``timestamp``, ``code``, ``open`` and ``close``. Targets
    require ``timestamp``, ``code`` and ``weight``. Both use timezone-aware
    bar-end timestamps, unique per code. Supply a common, non-overlapping bar
    grid so the next bar opens at or after the signal time. A target is a full
    portfolio snapshot. Weights are fractions of pre-cost opening NAV, starting
    from one unit of cash.

    Returns per-bar performance and nonzero closing positions as Arrow tables.
    Returns are simple and net of proportional trading costs. Quantities carry
    across gaps in the supplied bars. A target on the final bar expires.
    Set return_fills to include a third table of nonzero net trades at the open,
    labelled by the execution bar's end and the previous signal's timestamp.
    """
    _check_return_fills(return_fills)
    fee_rate = float(transaction_cost_bps) / 10_000
    if not np.isfinite(fee_rate) or fee_rate < 0.0:
        raise ValueError("transaction_cost_bps must be finite and nonnegative")
    bars = prepare_intraday_bars(bars)
    targets = prepare_intraday_targets(targets)

    times = as_arrow_array(pc.cast(bars["timestamp"], pa.int64())).to_numpy()
    bar_offsets = _section_offsets(times)
    bar_times = times[bar_offsets[:-1]]
    target_times = as_arrow_array(pc.cast(targets["timestamp"], pa.int64())).to_numpy()
    target_offsets = _section_offsets(target_times)
    signal_times = target_times[target_offsets[:-1]]
    signal_bars = np.searchsorted(bar_times, signal_times)
    if np.any(signal_bars == bar_times.size) or np.any(bar_times[signal_bars] != signal_times):
        raise ValueError("Every target timestamp must match a bar timestamp")
    executable = signal_bars + 1 < bar_times.size
    signals = np.full(bar_times.size, -1, dtype=np.int64)
    signals[signal_bars[executable] + 1] = np.flatnonzero(executable)

    codes = pc.unique(bars["code"])
    codes = pc.take(codes, pc.sort_indices(codes))
    market_codes = as_arrow_array(pc.index_in(bars["code"], value_set=codes)).to_numpy()
    target_codes = pc.fill_null(pc.index_in(targets["code"], value_set=codes), -1)
    target_codes = as_arrow_array(target_codes).to_numpy()
    target_weights = column_values(targets, "weight")
    opens = column_values(bars, "open")
    closes = column_values(bars, "close")

    cash = nav = 1.0
    held_codes = market_codes[:0]
    quantities = np.empty(0)
    net_returns, navs, turnovers, costs, leverages = np.empty((5, bar_times.size))
    position_rows, position_weights = [], []
    trades = []
    for bar, time_ns in enumerate(bar_times):
        timestamp = np.datetime64(int(time_ns), "ns")
        start, stop = bar_offsets[bar : bar + 2]
        bar_codes = market_codes[start:stop]
        held_rows = start + _quote_rows(bar_codes, held_codes, timestamp)
        held_values = quantities * opens[held_rows]
        open_nav = cash + held_values.sum()
        _check_nav(open_nav, timestamp)

        turnover = cost = 0.0
        signal = signals[bar]
        if signal >= 0:
            first, last = target_offsets[signal : signal + 2]
            weights = target_weights[first:last]
            active = weights != 0.0
            new_codes = target_codes[first:last][active]
            new_rows = start + _quote_rows(bar_codes, new_codes, timestamp)
            new_values = weights[active] * open_nav

            traded = np.zeros(stop - start)
            traded[held_rows - start] = -held_values
            traded[new_rows - start] += new_values
            turnover = np.abs(traded).sum() / open_nav
            cost = turnover * fee_rate
            net_open_nav = open_nav * (1.0 - cost)
            _check_nav(net_open_nav, timestamp)
            if return_fills:
                filled = np.flatnonzero(traded)
                if filled.size:
                    trades.append((start + filled, signal_times[signal], traded[filled], open_nav))
            cash = net_open_nav - new_values.sum()
            held_codes, held_rows = new_codes, new_rows
            quantities = new_values / opens[new_rows]

        close_values = quantities * closes[held_rows]
        close_nav = cash + close_values.sum()
        _check_nav(close_nav, timestamp)
        weights_at_close = close_values / close_nav
        net_returns[bar] = close_nav / nav - 1.0
        navs[bar] = close_nav
        turnovers[bar] = turnover
        costs[bar] = cost
        leverages[bar] = np.abs(weights_at_close).sum()
        nav = close_nav
        if held_rows.size:
            position_rows.append(held_rows)
            position_weights.append(weights_at_close)

    timestamps = pc.take(bars["timestamp"], bar_offsets[:-1])
    signal_rows = pa.array(np.arange(len(bar_times)) - 1, mask=signals < 0)
    returns = pa.table(
        {
            "timestamp": timestamps,
            "signal_timestamp": pc.take(timestamps, signal_rows),
            "return": net_returns,
            "nav": navs,
            "turn_over": turnovers,
            "transaction_cost": costs,
            "leverage": leverages,
        }
    )
    if position_rows:
        positions = bars.select(KEYS).take(np.concatenate(position_rows))
        weights = pa.array(np.concatenate(position_weights))
    else:
        positions = bars.select(KEYS).slice(0, 0)
        weights = pa.array([], type=pa.float64())
    positions = positions.append_column("weight", weights)
    if return_fills:
        return returns, positions, _fill_table(bars, trades, fee_rate)
    return returns, positions


@overload
def run_sql_intraday_backtest(
    engine,
    start,
    end,
    *,
    strategy_id: int,
    bar_set_id: int = 1,
    transaction_cost_bps: float = 0.0,
    return_fills: Literal[False] = False,
) -> _Replay: ...


@overload
def run_sql_intraday_backtest(
    engine,
    start,
    end,
    *,
    strategy_id: int,
    bar_set_id: int = 1,
    transaction_cost_bps: float = 0.0,
    return_fills: Literal[True],
) -> _ReplayWithFills: ...


@overload
def run_sql_intraday_backtest(
    engine,
    start,
    end,
    *,
    strategy_id: int,
    bar_set_id: int = 1,
    transaction_cost_bps: float = 0.0,
    return_fills: bool,
) -> Union[_Replay, _ReplayWithFills]: ...


def run_sql_intraday_backtest(
    engine,
    start,
    end,
    *,
    strategy_id: int,
    bar_set_id: int = 1,
    transaction_cost_bps: float = 0.0,
    return_fills: bool = False,
) -> Union[_Replay, _ReplayWithFills]:
    """Replay one SQL bar set and strategy over an inclusive range, optionally returning fills."""
    _check_return_fills(return_fills)
    bars, targets = engine.fetch_intraday_data(
        start, end, strategy_id=strategy_id, bar_set_id=bar_set_id
    )
    return run_intraday_backtest(
        bars, targets, transaction_cost_bps=transaction_cost_bps, return_fills=return_fills
    )

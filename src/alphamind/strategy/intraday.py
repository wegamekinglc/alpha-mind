from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import TableInput, as_arrow_array, column_values
from alphamind.data.intraday import KEYS, prepare_intraday_bars, prepare_intraday_targets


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


def run_intraday_backtest(
    bars: TableInput, targets: TableInput, *, transaction_cost_bps: float = 0.0
) -> tuple[pa.Table, pa.Table]:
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
    """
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
    return returns, positions.append_column("weight", weights)


def run_sql_intraday_backtest(
    engine, start, end, *, strategy_id: int, bar_set_id: int = 1, transaction_cost_bps: float = 0.0
) -> tuple[pa.Table, pa.Table]:
    """Replay one SQL bar set and strategy over an inclusive timestamp range."""
    bars, targets = engine.fetch_intraday_data(
        start, end, strategy_id=strategy_id, bar_set_id=bar_set_id
    )
    return run_intraday_backtest(bars, targets, transaction_cost_bps=transaction_cost_bps)

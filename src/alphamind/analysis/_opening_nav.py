"""Reconcile intraday executions to quotes and signed closing snapshots."""

import math
from fractions import Fraction
from itertools import chain

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import as_arrow_array, column_values, validate_unique_keys
from alphamind.data.intraday import KEYS, prepare_intraday_bars, sort_intraday_panel


def _prices(quotes, keys, field):
    if not len(keys):
        return np.empty(0)
    requested = keys.select(KEYS).append_column("_row", pa.array(np.arange(len(keys))))
    matched = requested.join(quotes.select([*KEYS, field]), keys=KEYS, join_type="left outer")
    if matched[field].null_count:
        i = pc.index(pc.is_null(matched[field]), True).as_py()
        raise ValueError(
            f"Missing {field} quote at {matched['timestamp'][i]} for {matched['code'][i]}"
        )
    return column_values(matched.sort_by("_row"), field)


def _opening_weights(weights, opens, closes):
    # Either division can overflow before multiplication brings the result
    # back in range. Combine binary exponents separately from the mantissas.
    w, ew = np.frexp(weights)
    opening, eo = np.frexp(opens)
    closing, ec = np.frexp(closes)
    with np.errstate(over="ignore", under="ignore"):
        marked = np.ldexp(w * (opening / closing), ew + eo - ec)
    # Active weights and prices are nonzero. A subnormal or zero contribution
    # may regain significance after multiplying by NAV, so revalue that bar.
    marked[np.abs(marked) < np.finfo(float).tiny] = np.nan
    return marked


def _next_open_nav(nav, weights, marked, opens, closes):
    try:
        growth = math.fsum(chain((1.0,), -weights, marked))
        value = nav * growth
        if 0 < value < math.inf:
            return value
    except (OverflowError, ValueError):
        # fsum can overflow or encounter infinities of opposite signs.
        pass

    # Include NAV before rounding each holding to its opening market value.
    # Summing binary fractions keeps the accumulator's denominator bounded.
    base = total = Fraction(nav)
    for weight, opening, closing in zip(weights, opens, closes):
        held = base * Fraction(weight)
        amount = float(held * Fraction(opening) / Fraction(closing))
        total += Fraction(amount) - held
    return float(total)


def _opening_nav(performance, quotes, positions):
    times = performance["timestamp"]
    validate_unique_keys(positions, KEYS, "Closing positions")
    if pc.index_in(positions["timestamp"], value_set=times).null_count:
        raise ValueError("Every closing position timestamp must match a performance timestamp")
    active = sort_intraday_panel(positions.filter(pc.not_equal(positions["weight"], 0.0)))
    bar = pc.index_in(active["timestamp"], value_set=times).to_numpy()
    weights = column_values(active, "weight")
    closes = _prices(quotes, active, "close")
    # A missing snapshot is cash. Every non-final holding, even an exit, needs
    # the very next open on the performance grid.
    count = np.searchsorted(bar, len(times) - 1)
    following = active.slice(0, count).set_column(0, "timestamp", times.take(bar[:count] + 1))
    opens = _prices(quotes, following, "open")
    marked = _opening_weights(weights[:count], opens, closes[:count])

    nav = column_values(performance, "nav")
    leverage = column_values(performance, "leverage")
    expected = np.ones(len(times))
    start = 0
    for i, stop in enumerate(np.cumsum(np.bincount(bar, minlength=len(times)))):
        rows = slice(start, stop)
        current = weights[rows]
        try:
            gross = math.fsum(np.abs(current))
        except OverflowError as exc:
            raise ValueError(f"Nonfinite position total at {times[i]}") from exc
        if (
            leverage[i] < 0
            or (leverage[i] > 0) != bool(len(current))
            or abs(leverage[i] - gross) > 1e-12 + 1e-9 * gross
        ):
            raise ValueError(f"leverage at {times[i]} is {leverage[i]}, expected {gross}")
        if i + 1 < len(times):
            try:
                expected[i + 1] = _next_open_nav(
                    float(nav[i]), current, marked[rows], opens[rows], closes[rows]
                )
            except OverflowError:
                expected[i + 1] = math.inf
            if not 0 < expected[i + 1] < np.inf:
                raise ValueError(f"Expected finite positive open_nav at {times[i + 1]}")
        start = stop
    return expected


def check_opening_nav(performance, fills, bars, positions):
    quotes = prepare_intraday_bars(bars)
    times = performance["timestamp"]
    if not pc.unique(quotes["timestamp"]).equals(as_arrow_array(times)):
        raise ValueError("Bars must match every performance timestamp")
    expected = _opening_nav(performance, quotes, positions)
    prices = _prices(quotes, fills, "open")
    if "fill_price" in fills.column_names:
        actual = column_values(fills, "fill_price")
        wrong = np.flatnonzero(actual != prices)
        if wrong.size:
            i = int(wrong[0])
            raise ValueError(
                f"fill_price at {fills['timestamp'][i]} for {fills['code'][i]} "
                f"is {actual[i]}, expected open {prices[i]}"
            )
    indices = pc.index_in(fills["timestamp"], value_set=times).to_numpy()
    opening = expected[indices]
    actual = column_values(fills, "open_nav")
    wrong = np.flatnonzero(~np.isclose(actual, opening, rtol=1e-9, atol=1e-12))
    if wrong.size:
        i = int(wrong[0])
        raise ValueError(
            f"open_nav at {fills['timestamp'][i]} for {fills['code'][i]} "
            f"is {actual[i]}, expected {opening[i]}"
        )

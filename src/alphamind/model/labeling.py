"""First-touch labels and secondary targets from recorded forward predictions."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import (
    as_arrow,
    column_values,
    to_numpy,
    validate_unique_keys,
    with_column,
)
from alphamind.model.validation import _count, sample_index

_KEYS = ["trade_date", "code"]


def _net(side, dx, bps):
    cost = float(bps) / 10000.0
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Expected nonnegative finite transaction costs")
    return side * np.expm1(dx) - cost


def _targets(table, net, meta):
    valid = np.isfinite(net)
    target = net > 0 if meta else np.sign(net)
    table = with_column(table, "net_return", pa.array(net, mask=~valid))
    return with_column(
        table, "target", pa.array(np.where(valid, target, 0).astype(np.int8), mask=~valid)
    )


def _touch(bars, entry, direction, profit, stop, horizon):
    upper = entry + direction * entry * profit
    lower = entry - direction * entry * stop
    if min(upper, lower) <= 0 or not np.isfinite([upper, lower]).all():
        raise ValueError("Barrier prices must be finite and positive")
    for i, bar in enumerate(bars):
        close = bar[0]
        if len(bar) == 1:
            opening = close
        else:
            opening, high, low = bar[1:]
        # Test the opening print first, including gaps past either barrier.
        if direction * (opening - upper) >= 0:
            return i, "profit", opening
        if direction * (opening - lower) <= 0:
            return i, "stop", opening
        if len(bar) > 1:
            win, loss = (
                (high >= upper, low <= lower) if direction > 0 else (low <= upper, high >= lower)
            )
            if win and loss:
                return i, "ambiguous", np.nan
            if win:
                return i, "profit", upper
            if loss:
                return i, "stop", lower
    if len(bars) == horizon:
        return horizon - 1, "vertical", bars[-1, 0]
    return None, "censored", np.nan


def triple_barrier_labels(
    prices, events, *, horizon, take_profit, stop_loss, mode="close", transaction_cost_bps=0.0
):
    """Enter at the event close, scan subsequent bars and retain the first actual exit."""
    horizon = _count(horizon, "horizon")
    prices, events = as_arrow(prices), as_arrow(events)
    validate_unique_keys(prices, _KEYS, "Prices")
    validate_unique_keys(events, _KEYS, "Events")
    if mode not in ("close", "ohlc") or not events.num_rows:
        raise ValueError("Use close or ohlc mode and nonempty events")
    fields = ["close"] if mode == "close" else ["close", "open", "high", "low"]
    if not set(fields) <= set(prices.column_names):
        raise ValueError("Missing required OHLC prices")
    prices = prices.sort_by([("code", "ascending"), ("trade_date", "ascending")])
    data = to_numpy(prices, fields, dtype=float)
    if not np.isfinite(data).all() or np.any(data <= 0):
        raise ValueError("Prices must be positive and finite")
    if mode == "ohlc":
        close, opening, high, low = data.T
        if np.any((low > np.minimum(opening, close)) | (high < np.maximum(opening, close))):
            raise ValueError("Inconsistent OHLC values")
    n = len(events)
    lookup = prices.select(_KEYS).append_column("bar", pa.array(np.arange(len(prices))))
    keys = events.select(_KEYS).append_column("row", pa.array(np.arange(n)))
    entries = keys.join(lookup, keys=_KEYS, join_type="left outer").sort_by("row")["bar"]
    if entries.null_count:
        raise ValueError("Missing entry price")
    meta = "side" in events.column_names
    side = column_values(events, "side") if meta else np.ones(n)
    scale = (
        column_values(events, "volatility") if "volatility" in events.column_names else np.ones(n)
    )
    if not np.isin(side, [-1, 1]).all():
        raise ValueError("side must be +1 or -1")
    if (
        not np.isfinite(scale).all()
        or np.any(scale <= 0)
        or not (take_profit > 0 and stop_loss > 0)
    ):
        raise ValueError("Volatility and thresholds must be positive")
    codes = column_values(prices, "code")
    ends = np.r_[np.flatnonzero(codes[1:] != codes[:-1]) + 1, len(prices)]
    start, end, touches = [], [], []
    exits = np.empty(n)
    for i, entry in enumerate(entries.to_numpy()):
        first = entry + 1
        stop = min(first + horizon, ends[np.searchsorted(ends, entry, side="right")])
        offset, touch, exits[i] = _touch(
            data[first:stop],
            data[entry, 0],
            side[i],
            take_profit * scale[i],
            stop_loss * scale[i],
            horizon,
        )
        touches.append(touch)
        start.append(first if first < stop else None)
        end.append(None if offset is None else first + offset)
    initial = data[entries.to_numpy(), 0]
    dx = np.log(exits / initial)
    result = events
    for field, values in (
        ("label_start", pc.take(prices["trade_date"], pa.array(start, type=pa.int64()))),
        ("label_end_date", pc.take(prices["trade_date"], pa.array(end, type=pa.int64()))),
        ("touch", touches),
        ("entry_price", initial),
        ("exit_price", pa.array(exits, from_pandas=True)),
        ("dx", pa.array(dx, from_pandas=True)),
    ):
        result = with_column(result, field, values)
    sample_index(result)
    return _targets(result, _net(side, dx, transaction_cost_bps), meta)


def meta_labels(run, *, transaction_cost_bps=0.0, threshold=0.0):
    """Turn signed walk-forward scores into after-cost acceptance targets."""
    trials, folds, pred = (as_arrow(run[key]) for key in ("trials", "folds", "predictions"))
    if (
        len(trials) != 1
        or trials["validation"][0].as_py() != "walk_forward"
        or trials["status"][0].as_py() != "completed"
        or "path_id" in pred.column_names
    ):
        raise ValueError("A completed walk_forward run is required")
    keys = ["trial_id", "fold_id", "model_id"]
    validate_unique_keys(folds, keys, "Folds")
    validate_unique_keys(pred, _KEYS, "Prediction fold")
    clock = (
        "decision_at"
        if {"decision_at", "label_available_at"} <= set(pred.column_names)
        else "trade_date"
    )
    check = pred.group_by(keys).aggregate(
        [("trade_date", "min"), ("trade_date", "max"), ("code", "count")]
    )
    check = check.join(
        folds.select(
            keys + ["test_start", "test_end", "test_rows", "train_end", "latest_label_available_at"]
        ),
        keys=keys,
        join_type="inner",
    )
    cutoff = pred.group_by(keys).aggregate([(clock, "min")]).rename_columns(keys + ["cutoff"])
    check = check.join(cutoff, keys=keys, join_type="inner")
    if (
        len(check) != len(folds)
        or pc.sum(check["code_count"]).as_py() != len(pred)
        or not pc.all(pc.equal(pred["trial_id"], trials["trial_id"][0])).as_py()
        or not check["test_start"].equals(check["trade_date_min"])
        or not check["test_end"].equals(check["trade_date_max"])
        or not check["test_rows"].equals(check["code_count"])
        or not pc.all(pc.less(check["train_end"], check["test_start"])).as_py()
        or not pc.all(pc.less(check["latest_label_available_at"], check["cutoff"])).as_py()
    ):
        raise ValueError("Prediction records do not match forward folds")
    score = column_values(pred, "prediction")
    if not np.isfinite(score).all() or not np.isfinite(threshold):
        raise ValueError("Expected finite primary scores and threshold")
    side = np.sign(score - threshold).astype(np.int8)
    dx = column_values(pred, "dx").astype(float)
    net = np.where(side == 0, np.nan, _net(side, dx, transaction_cost_bps))
    result = pred.drop(["target", "prediction"]).append_column("primary_score", pred["prediction"])
    result = result.append_column("side", pa.array(side))
    return _targets(result, net, True)

"""Time-aware validation of daily Arrow panels. Indices always refer to input rows."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import as_arrow, validate_unique_keys

_TIMESTAMP = pa.timestamp("us", tz="UTC")


@dataclass(frozen=True)
class TimeFold:
    fold_id: int
    train: pa.Array
    test: pa.Array
    immature: int = 0
    purged: int = 0
    embargoed: int = 0
    test_groups: tuple = ()
    path_ids: tuple = ()
    group_sizes: tuple = ()


def _count(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _time(table, name, default=None):
    if name not in table.column_names:
        if default is not None:
            return default
        raise ValueError(f"Missing {name}")
    value = table[name]
    if pa.types.is_string(value.type):
        value = pc.cast(value, pa.timestamp("us"))
    if not (pa.types.is_timestamp(value.type) or pa.types.is_null(value.type)):
        raise ValueError(f"Expected a timestamp for {name}")
    return pc.cast(value, _TIMESTAMP)


def _require(condition, message):
    if not pc.all(pc.fill_null(condition, False)).as_py():
        raise ValueError(message)


def sample_index(panel) -> pa.Table:
    """Sort daily sample metadata and retain each original zero-based row position."""
    table = as_arrow(panel)
    if not table.num_rows or "code" not in table.column_names:
        raise ValueError("Expected a nonempty panel with code")
    dates = _time(table, "trade_date")
    decision = _time(table, "decision_at", dates)
    feature = _time(table, "feature_available_at", dates)
    end = _time(table, "label_end_date")
    start = _time(table, "label_start", pa.nulls(table.num_rows, type=_TIMESTAMP))
    available = _time(table, "label_available_at", end)
    _require(
        pc.equal(pc.floor_temporal(decision, unit="day"), dates),
        "trade_date must be the UTC day of decision_at",
    )
    _require(
        pc.less_equal(feature, decision), "feature_available_at must precede or equal decision_at"
    )
    _require(
        pc.or_kleene(pc.is_null(end), pc.greater(end, decision)),
        "label_end_date must follow decision_at",
    )
    _require(
        pc.or_kleene(
            pc.is_null(start),
            pc.and_kleene(
                pc.greater(start, decision),
                pc.or_kleene(pc.is_null(end), pc.less_equal(start, end)),
            ),
        ),
        "label_start must follow the decision and be no later than label_end_date",
    )
    _require(
        pc.or_kleene(pc.is_null(available), pc.greater_equal(available, end)),
        "label_available_at cannot precede label_end_date",
    )
    index = pa.table(
        {
            "trade_date": dates,
            "code": table["code"],
            "row_index": np.arange(table.num_rows, dtype=np.int64),
            "feature_available_at": feature,
            "decision_at": decision,
            "label_start": start,
            "label_end_date": end,
            "label_available_at": available,
        }
    )
    validate_unique_keys(index, ["trade_date", "code"], "Sample index")
    return index.sort_by([("trade_date", "ascending"), ("code", "ascending")])


def _date_offsets(index):
    dates = index["trade_date"].to_numpy()
    days, starts = np.unique(dates, return_index=True)
    return days, np.append(starts, len(dates))


def walk_forward_splits(panel, *, min_train_dates, train_dates=None, test_dates=1):
    """Yield expanding or rolling folds. Only published labels enter each training set."""
    table = as_arrow(panel)
    index = sample_index(table)
    # A date-only end carries no evidence that a same-day decision saw the label.
    clock = "decision_at" if "label_available_at" in table.column_names else "trade_date"
    days, offsets = _date_offsets(index)
    first = _count(min_train_dates, "min_train_dates")
    step = _count(test_dates, "test_dates")
    if first >= len(days):
        raise ValueError("min_train_dates leaves no test dates")
    if train_dates is not None:
        train_dates = _count(train_dates, "train_dates", first)
    rows = index["row_index"].combine_chunks()
    for fold, i in enumerate(range(first, len(days), step)):
        begin = offsets[max(0, i - train_dates)] if train_dates else 0
        boundary, stop = offsets[i], offsets[min(i + step, len(days))]
        test = rows.slice(boundary, stop - boundary)
        cutoff = pc.min(index[clock].slice(boundary, offsets[i + 1] - boundary))
        available = index["label_available_at"].slice(begin, boundary - begin)
        train = rows.slice(begin, boundary - begin).filter(
            pc.less(available, cutoff).combine_chunks()
        )
        if not len(train):
            raise ValueError(f"No eligible training labels before {cutoff.as_py()}")
        yield TimeFold(fold, train, test, immature=int(boundary - begin - len(train)))


def purged_kfold_splits(panel, *, n_splits=5, embargo=0):
    """Hold out whole dates, purge shared closed return intervals, then embargo dates."""
    yield from _purged(panel, n_splits, 1, embargo, "n_splits")


def combinatorial_purged_splits(panel, *, n_groups=6, test_groups=2, embargo=0):
    """Assign each test group's successive appearances to successive complete paths."""
    yield from _purged(panel, n_groups, test_groups, embargo, "n_groups")


def _purged(panel, n_groups, test_groups, embargo, name):
    index = sample_index(panel)
    days, offsets = _date_offsets(index)
    n_groups = _count(n_groups, name, 2)
    test_groups = _count(test_groups, "test_groups")
    if test_groups >= n_groups:
        raise ValueError("test_groups must be smaller than the group count")
    embargo = _count(embargo, "embargo", 0)
    if n_groups > len(days):
        raise ValueError(f"{name} exceeds the number of dates")
    for field in ("label_start", "label_end_date"):
        if index[field].null_count:
            raise ValueError(f"Purging requires complete {field} values")
    starts = index["label_start"].to_numpy()
    ends = index["label_end_date"].to_numpy()
    rows = index["row_index"].combine_chunks()
    blocks = [
        np.arange(offsets[g[0]], offsets[g[-1] + 1])
        for g in np.array_split(np.arange(len(days)), n_groups)
    ]
    paths = [0] * n_groups
    for fold, groups in enumerate(combinations(range(n_groups), test_groups)):
        selected = [blocks[i] for i in groups]
        test = np.concatenate(selected)
        # An interval overlaps if some test start precedes its end and the
        # corresponding test end reaches its start. Keep holes in the union.
        order = test[np.argsort(starts[test])]
        last = np.searchsorted(starts[order], ends, side="right") - 1
        high = np.maximum.accumulate(ends[order])
        overlap = (last >= 0) & (high[last] >= starts)
        overlap[test] = False
        keep = ~overlap
        keep[test] = False
        removed = 0
        if embargo:
            for segment in np.split(test, np.flatnonzero(np.diff(test) > 1) + 1):
                after = np.searchsorted(days, ends[segment].max(), side="right")
                gap = slice(offsets[after], offsets[min(after + embargo, len(days))])
                removed += int(keep[gap].sum())
                keep[gap] = False
        if not keep.any():
            raise ValueError(f"No eligible training rows for purged fold {fold}")
        yield TimeFold(
            fold,
            rows.filter(pa.array(keep)),
            rows.take(pa.array(test)),
            purged=int(overlap.sum()),
            embargoed=removed,
            test_groups=groups,
            path_ids=tuple(paths[i] for i in groups),
            group_sizes=tuple(map(len, selected)),
        )
        for i in groups:
            paths[i] += 1


def _dates(x):
    if "trade_date" not in x.column_names:
        return None
    dates = _time(x, "trade_date")
    if dates.null_count:
        raise ValueError("Missing trade_date for validation")
    return pc.floor_temporal(dates, unit="day").to_numpy()


def _mature(x, dates, cutoff):
    valid = dates < cutoff
    for name in ("label_end_date", "label_available_at"):
        if name in x.column_names:
            known = _time(x, name).to_numpy()
            valid &= (known > dates) & (known < cutoff)
    return valid


def _holdout(x, size):
    dates = _dates(x)
    if dates is None:
        warnings.warn(
            "eval_sample without trade_date uses trailing rows. Pass dated inputs "
            "or an explicit eval_set to keep dates together.",
            UserWarning,
            stacklevel=3,
        )
        dates = np.arange(x.num_rows)
    unique = np.unique(dates)
    if not isinstance(size, Integral):
        if not 0 < size < 1:
            raise ValueError("Fractional eval_sample must be between zero and one")
        size = math.ceil(len(unique) * size)
    if isinstance(size, bool) or not 0 < size < len(unique):
        raise ValueError("eval_sample must leave training and validation observations")
    cutoff = unique[-size]
    train = _mature(x, dates, cutoff) if "trade_date" in x.column_names else dates < cutoff
    if not train.any():
        raise ValueError("No eligible training labels before validation")
    return np.flatnonzero(train), np.flatnonzero(dates >= cutoff)

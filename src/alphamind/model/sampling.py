"""Per-security overlap on observed bars, with closed event intervals."""

import numpy as np
import pyarrow as pa

from alphamind.data.arrow import as_arrow, validate_unique_keys
from alphamind.model.validation import _count, sample_index


def _intervals(events, observations):
    index = sample_index(events)
    fields = ["label_start", "label_end_date"]
    if any(index[name].null_count for name in fields):
        raise ValueError("Uniqueness requires complete label_start and label_end_date")
    keys = ["code", "trade_date"]
    if observations is None:
        grid = pa.concat_tables(
            [index.select(["code", name]).rename_columns(keys) for name in ["trade_date"] + fields]
        )
        grid = grid.group_by(keys).aggregate([])
    else:
        grid = as_arrow(observations).select(keys)
        validate_unique_keys(grid, keys, "Observations")
    # Place each security on a disjoint contiguous slice of the observation axis.
    grid = grid.sort_by([(key, "ascending") for key in keys])
    grid = grid.append_column("bar", pa.array(np.arange(grid.num_rows, dtype=np.int64)))

    def locate(field):
        values = index.select(["code", field, "row_index"]).rename_columns(keys + ["row_index"])
        bars = values.join(grid, keys=keys, join_type="left outer").sort_by("row_index")["bar"]
        if bars.null_count:
            raise ValueError(f"Missing observation for {field} endpoint")
        return bars.to_numpy()

    return locate(fields[0]), locate(fields[1]) + 1, grid.num_rows


def _average(values, start, stop):
    sums = np.r_[0.0, np.cumsum(values)]
    return (sums[stop] - sums[start]) / (stop - start)


def sample_uniqueness(events, *, observations=None):
    """Return average reciprocal concurrency and mean-one weights in input order."""
    table = as_arrow(events)
    start, stop, n = _intervals(table, observations)
    changes = np.bincount(start, minlength=n + 1) - np.bincount(stop, minlength=n + 1)
    counts = np.cumsum(changes[:-1])
    uniqueness = _average(1.0 / np.maximum(1, counts), start, stop)
    return (
        table.select(["trade_date", "code"])
        .append_column("uniqueness", pa.array(uniqueness))
        .append_column("sample_weight", pa.array(uniqueness / uniqueness.mean()))
    )


def sequential_bootstrap(events, *, draws=None, seed, observations=None):
    """Draw events with replacement according to marginal average uniqueness."""
    table = as_arrow(events)
    start, stop, n = _intervals(table, observations)
    size = table.num_rows if draws is None else _count(draws, "draws")
    rng = np.random.default_rng(seed)
    counts = np.zeros(n, dtype=np.int64)
    rows = np.empty(size, dtype=np.int64)
    for i in range(size):
        scores = _average(1.0 / (counts + 1), start, stop)
        row = rng.choice(len(scores), p=scores / scores.sum())
        counts[start[row] : stop[row]] += 1
        rows[i] = row
    return (
        table.select(["trade_date", "code"])
        .take(rows)
        .append_column("draw", pa.array(np.arange(size, dtype=np.int64)))
        .append_column("row_index", pa.array(rows))
    )

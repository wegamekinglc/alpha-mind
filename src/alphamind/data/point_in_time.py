from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from itertools import groupby
from numbers import Integral

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import TableInput, _as_table, as_arrow_array, validate_unique_keys

_UTC_NS = pa.timestamp("ns", tz="UTC")
_PROVENANCE = ("observation_date", "available_at")


def _validate_names(names, option):
    if (
        not isinstance(names, Sequence)
        or isinstance(names, str)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{option} must be an ordered sequence of distinct non-empty names")


def _market_days(column, field):
    if pa.types.is_date32(column.type):
        return column
    if not pa.types.is_timestamp(column.type):
        raise ValueError(f"{field} must be date32 or a timestamp at midnight UTC")
    utc = column.cast(pa.timestamp(column.type.unit, tz="UTC"))
    try:
        days = utc.cast(pa.date32())
        # Check the original precision, including sub-microsecond offsets.
        if not utc.equals(days.cast(utc.type)):
            raise ValueError(f"{field} must be midnight UTC")
    except pa.ArrowException as exc:
        raise ValueError(f"Invalid {field}: {exc}") from exc
    return days


def _keys(table, source, day, instant):
    for name in ("code", day, instant):
        if table.schema.get_field_index(name) < 0:
            raise ValueError(f"{source} requires exactly one {name} column")
    codes = table["code"]
    if not (pa.types.is_string(codes.type) or pa.types.is_large_string(codes.type)):
        raise ValueError(f"{source}.code must be an Arrow UTF-8 string")
    if pc.any(pc.equal(codes, "")).as_py():
        raise ValueError(f"{source}.code must be non-empty")
    dates = _market_days(table[day], f"{source}.{day}")
    times = table[instant]
    if not pa.types.is_timestamp(times.type) or times.type.tz is None:
        raise ValueError(f"{source}.{instant} must be a timezone-aware Arrow timestamp")
    if times.null_count:
        raise ValueError(f"{source}.{instant} contains nulls")
    try:
        nanos = times.cast(_UTC_NS).cast(pa.int64())
    except pa.ArrowException as exc:
        raise ValueError(f"Invalid {source}.{instant}: {exc}") from exc
    return pa.table(
        {"code": codes.cast(pa.large_string()), day: dates.cast(pa.int32()), instant: nanos}
    )


def _group_key(decisions, name):
    if decisions.schema.get_field_index(name) < 0:
        raise ValueError(f"cutoff_by requires exactly one decisions.{name} column")
    column = decisions[name]
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    if pa.types.is_nested(column.type):
        raise ValueError(f"cutoff_by column {name} must contain groupable scalars")
    if column.null_count:
        raise ValueError(f"cutoff_by column {name} contains nulls")
    if pa.types.is_floating(column.type):
        # Arrow hashes signed zeros separately. Group equal numbers together.
        column = pc.add(column.cast(pa.float64()), 0.0)
        if pc.any(pc.is_nan(column)).as_py():
            raise ValueError(f"cutoff_by column {name} contains NaN")
    if hasattr(pa, "string_view") and column.type == pa.string_view():
        column = column.cast(pa.large_string())
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        if pc.any(pc.equal(column, "")).as_py():
            raise ValueError(f"cutoff_by column {name} contains empty strings")
    return column


def _group_cutoffs(decisions, times, cutoff_by):
    _validate_names(cutoff_by, "cutoff_by")
    if "trade_date" not in cutoff_by:
        raise ValueError("cutoff_by must include trade_date")
    try:
        keys = {f"key{i}": _group_key(decisions, name) for i, name in enumerate(cutoff_by)}
        rows = pa.table({**keys, "time": times, "row": np.arange(len(decisions))})
        groups = rows.group_by(list(keys)).aggregate([("time", "min"), ("row", "list")])
    except pa.ArrowException as exc:
        raise ValueError(f"Invalid cutoff_by columns {cutoff_by}: {exc}") from exc
    # Restore the original decision order, including rows with no matching version.
    members = groups["row_list"].combine_chunks()
    cutoffs = pc.take(groups["time_min"], pc.list_parent_indices(members))
    return cutoffs.take(pc.sort_indices(members.values))


def _events(keys, is_decision):
    events = keys.rename_columns(["code", "day", "time"])
    return events.append_column("decision", pa.repeat(is_decision, len(keys)))


def _matching_rows(decisions, versions, max_age_days):
    # Process releases before decisions on the same market date, in revision order.
    n_versions = len(versions)
    events = pa.concat_tables([_events(versions, False), _events(decisions, True)])
    codes = pc.dictionary_encode(as_arrow_array(events["code"])).indices
    events = events.set_column(0, "code", codes)
    order = pc.sort_indices(
        events, sort_keys=[(name, "ascending") for name in ("code", "day", "decision", "time")]
    )
    codes = codes.to_numpy()
    days = events["day"].cast(pa.int64()).to_numpy()
    times = events["time"].to_numpy()
    matches = [None] * len(decisions)
    current_code = None
    releases, rows = [], []
    for row in order.cast(pa.int64()).to_numpy():
        if codes[row] != current_code:
            current_code = codes[row]
            releases.clear()
            rows.clear()
        if row < n_versions:
            # A newer observation already visible at an older release supersedes it
            # for every cutoff. Remaining releases stay in increasing time order.
            while releases and releases[-1] >= times[row]:
                releases.pop()
                rows.pop()
            releases.append(times[row])
            rows.append(row)
            continue
        position = bisect_right(releases, times[row])
        if position:
            winner = rows[position - 1]
            if max_age_days is None or days[row] - days[winner] <= max_age_days:
                matches[row - n_versions] = winner
    return pa.array(matches, type=pa.int64())


def _take_column(column: pa.ChunkedArray, indices: pa.Array):
    if indices.null_count == len(indices):
        return pa.nulls(len(indices), type=column.type)
    try:
        return column.take(indices)
    except pa.ArrowInvalid:
        # Unifying dictionaries, including nested ones, can overflow their index type.
        if column.num_chunks < 2 or not (
            pa.types.is_dictionary(column.type) or pa.types.is_nested(column.type)
        ):
            raise
    except pa.ArrowNotImplementedError:
        if hasattr(pa, "string_view") and column.type == pa.string_view():
            # Use 64-bit offsets while gathering views across source chunks.
            try:
                return column.cast(pa.large_string()).take(indices).cast(column.type)
            except pa.ArrowNotImplementedError:
                # Arrow 16 lacks both casts. Build one array from selected scalars.
                return pa.array(
                    (column[i] if i is not None else None for i in indices.to_pylist()),
                    type=column.type,
                )

    # Consecutive source rows have the same offset from their output positions.
    # Slicing those runs retains the original chunks and their dictionaries.
    offsets = pc.subtract(indices, np.arange(len(indices), dtype=np.int64))
    chunks = []
    start = 0
    for offset, run in groupby(offsets.to_pylist()):
        length = sum(1 for _ in run)
        if offset is None:
            chunks.append(pa.nulls(length, type=column.type))
        else:
            chunks.extend(column.slice(start + offset, length).chunks)
        start += length
    return pa.chunked_array(chunks, type=column.type)


def join_point_in_time(
    decisions: TableInput,
    versions: TableInput,
    *,
    feature_columns: Sequence[str],
    max_age_days: int | None = None,
    cutoff_by: Sequence[str] | None = None,
) -> pa.Table:
    """Align each decision with the most recent visible observation and its latest revision.

    Match on code, requiring observation_date <= trade_date and available_at <= decision_at.
    Dates must be date32 or UTC midnight labels. Event timestamps must be timezone-aware.
    The optional age limit counts calendar days inclusively. Supply cutoff_by including
    trade_date to use the earliest decision_at of every group as its shared cutoff.
    Group membership must be known by that time.

    Preserve decision order and append the requested features, observation_date and
    available_at from one version, or nulls for unmatched rows. Grouped results also
    include cutoff_at at UTC nanosecond precision, even on unmatched rows.
    """
    _validate_names(feature_columns, "feature_columns")
    if max_age_days is not None and (
        isinstance(max_age_days, (bool, np.timedelta64))
        or not isinstance(max_age_days, Integral)
        or max_age_days < 0
    ):
        raise ValueError("max_age_days must be a nonnegative integer or None")

    decisions = _as_table(decisions)
    versions = _as_table(versions)
    for name in feature_columns:
        if name in ("code", *_PROVENANCE):
            raise ValueError(f"feature_columns cannot include the version key {name}")
        if versions.schema.get_field_index(name) < 0:
            raise ValueError(f"versions requires exactly one {name} column")
    for name in (*feature_columns, *_PROVENANCE):
        if name in decisions.column_names:
            raise ValueError(f"decisions already contains {name}")

    decision_keys = _keys(decisions, "decisions", "trade_date", "decision_at")
    version_keys = _keys(versions, "versions", "observation_date", "available_at")
    validate_unique_keys(decision_keys, ["trade_date", "code"], "decisions")
    validate_unique_keys(version_keys, version_keys.column_names, "versions")
    if cutoff_by is not None:
        if "cutoff_at" in decisions.column_names or "cutoff_at" in feature_columns:
            raise ValueError("cutoff_at is reserved when cutoff_by is provided")
        cutoffs = _group_cutoffs(decisions, decision_keys["decision_at"], cutoff_by)
        decision_keys = decision_keys.set_column(2, "decision_at", cutoffs)
    indices = _matching_rows(decision_keys, version_keys, max_age_days)
    selected = versions.select(list(feature_columns))
    selected = selected.append_column(
        "observation_date", version_keys["observation_date"].cast(pa.date32())
    )
    selected = selected.append_column("available_at", version_keys["available_at"].cast(_UTC_NS))
    result = decisions
    for field, column in zip(selected.schema, selected.columns):
        result = result.append_column(field.with_nullable(True), _take_column(column, indices))
    if cutoff_by is not None:
        result = result.append_column("cutoff_at", cutoffs.cast(_UTC_NS))
    return result

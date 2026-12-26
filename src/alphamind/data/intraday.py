from __future__ import annotations

import datetime as dt
from numbers import Integral

import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import TableInput, _as_table

KEYS = ["timestamp", "code"]
TIMESTAMP = pa.timestamp("ns", tz="UTC")
SQL_CODE_LENGTH = 64
_KEY_FIELDS = [("timestamp", TIMESTAMP), ("code", pa.string())]
BAR_SCHEMA = pa.schema([*_KEY_FIELDS, ("open", pa.float64()), ("close", pa.float64())])
TARGET_SCHEMA = pa.schema([*_KEY_FIELDS, ("weight", pa.float64())])


def sort_intraday_panel(table: pa.Table) -> pa.Table:
    return table.sort_by([(key, "ascending") for key in KEYS])


def prepare_intraday_bars(data: TableInput) -> pa.Table:
    return _prepare_panel(data, "bars", BAR_SCHEMA)


def prepare_intraday_targets(data: TableInput) -> pa.Table:
    return _prepare_panel(data, "targets", TARGET_SCHEMA)


def _intraday_column(table, name, column, *, check_finite=True):
    array = table[column]
    if column in ("timestamp", "signal_timestamp"):
        if not pa.types.is_timestamp(array.type) or array.type.tz is None:
            raise ValueError(f"{name}.{column} must be a timezone-aware Arrow timestamp")
        return pc.cast(array, TIMESTAMP)
    if column == "code":
        code_type = array.type.value_type if pa.types.is_dictionary(array.type) else array.type
        if not (pa.types.is_string(code_type) or pa.types.is_large_string(code_type)):
            raise ValueError(f"{name}.code must contain strings")
        codes = pc.cast(array, pa.string())
        if codes.null_count:
            raise ValueError(f"{name}.code contains nulls")
        return codes
    if not (
        pa.types.is_floating(array.type)
        or pa.types.is_integer(array.type)
        or pa.types.is_decimal(array.type)
    ):
        raise ValueError(f"{name}.{column} must be numeric")
    array = pc.cast(array, pa.float64())
    if check_finite and pc.any(pc.invert(pc.is_finite(array))).as_py():
        raise ValueError(f"{name}.{column} must be finite")
    return array


def _prepare_panel(data: TableInput, name: str, schema: pa.Schema) -> pa.Table:
    table = _as_table(data)
    for column in schema.names:
        if table.schema.get_field_index(column) < 0:
            raise ValueError(f"{name} requires one {column} column")
        if table[column].null_count:
            raise ValueError(f"{name}.{column} contains nulls")

    values = []
    for column in schema.names:
        array = _intraday_column(table, name, column)
        if name == "bars" and column not in KEYS and pc.any(pc.less_equal(array, 0.0)).as_py():
            raise ValueError(f"{name}.{column} must be positive")
        values.append(array)

    table = sort_intraday_panel(pa.Table.from_arrays(values, schema=schema))
    if table.num_rows > 1:
        first, second = table.slice(0, table.num_rows - 1), table.slice(1)
        same_time = pc.equal(first["timestamp"], second["timestamp"])
        same_code = pc.equal(first["code"], second["code"])
        if pc.any(pc.and_(same_time, same_code)).as_py():
            raise ValueError(f"{name} contains duplicate (timestamp, code) keys")
    return table


def positive_bigint(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value < 2**63:
        raise ValueError(f"{name} must be a positive signed 64-bit integer")
    return int(value)


def _timestamp_ns(value, name):
    timestamp = pa.scalar(value) if isinstance(value, dt.datetime) else value
    if (
        not isinstance(timestamp, pa.TimestampScalar)
        or not timestamp.is_valid
        or timestamp.type.tz is None
    ):
        raise ValueError(f"{name} must be a timezone-aware datetime or Arrow timestamp scalar")
    return timestamp.cast(TIMESTAMP).value


def intraday_bounds(start, end, bar_set_id):
    first, last = _timestamp_ns(start, "start"), _timestamp_ns(end, "end")
    if first > last:
        raise ValueError("start must be at or before end")
    return first, last, positive_bigint(bar_set_id, "bar_set_id")


def intraday_storage_rows(panel: pa.Table, **identifiers) -> pa.Table:
    codes = panel["code"]
    if (
        pc.any(pc.greater(pc.utf8_length(codes), SQL_CODE_LENGTH)).as_py()
        or pc.any(pc.match_substring(codes, "\x00")).as_py()
    ):
        raise ValueError(
            f"Intraday code must contain at most {SQL_CODE_LENGTH} characters and no NUL"
        )
    rows = panel.set_column(0, "timestamp_ns", pc.cast(panel["timestamp"], pa.int64()))
    for name, value in identifiers.items():
        scalar = pa.scalar(positive_bigint(value, name), type=pa.int64())
        rows = rows.append_column(name, pa.repeat(scalar, rows.num_rows))
    return rows


def split_intraday_rows(rows: pa.Table) -> tuple[pa.Table, pa.Table]:
    is_target = pc.equal(pc.cast(rows["is_target"], pa.int64()), 1)
    bars = rows.select(BAR_SCHEMA.names).filter(pc.invert(is_target)).cast(BAR_SCHEMA)
    targets = rows.select(TARGET_SCHEMA.names).filter(is_target).cast(TARGET_SCHEMA)
    return sort_intraday_panel(bars), sort_intraday_panel(targets)

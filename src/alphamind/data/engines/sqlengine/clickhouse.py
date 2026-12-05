from __future__ import annotations

from urllib.parse import unquote, urlsplit

import pyarrow as pa

from alphamind.data.arrow import TableInput
from alphamind.data.intraday import (
    BAR_SCHEMA,
    TARGET_SCHEMA,
    intraday_bounds,
    intraday_storage_rows,
    positive_bigint,
    prepare_intraday_bars,
    prepare_intraday_targets,
    sort_intraday_panel,
    split_intraday_rows,
)

_BAR_DDL = """
CREATE TABLE IF NOT EXISTS intraday_bar (
    bar_set_id Int64,
    timestamp_ns Int64,
    code String,
    open Float64,
    close Float64
)
ENGINE = ReplacingMergeTree
ORDER BY (bar_set_id, timestamp_ns, code)
"""
_TARGET_DDL = """
CREATE TABLE IF NOT EXISTS intraday_target (
    bar_set_id Int64,
    strategy_id Int64,
    timestamp_ns Int64,
    code String,
    weight Float64
)
ENGINE = ReplacingMergeTree
ORDER BY (bar_set_id, strategy_id, timestamp_ns, code)
"""
_KEY_FIELDS = "timestamp_ns AS timestamp, code"
_RANGE = """
WHERE bar_set_id = {bar_set_id:Int64} AND timestamp_ns BETWEEN {start:Int64} AND {end:Int64}
"""
_BAR_SOURCE = f"FROM intraday_bar FINAL {_RANGE}"
_TARGET_SOURCE = "FROM intraday_target FINAL " + _RANGE + " AND strategy_id = {strategy_id:Int64}"


def _parameters(start, end, bar_set_id, **identifiers):
    first, last, bar_set_id = intraday_bounds(start, end, bar_set_id)
    return {
        "start": first,
        "end": last,
        "bar_set_id": bar_set_id,
        **{name: positive_bigint(value, name) for name, value in identifiers.items()},
    }


class SqlEngine:
    """ClickHouse-backed Arrow bar and target storage for intraday replay."""

    def __init__(self, dsn: str):
        url = urlsplit(dsn)
        if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
            raise ValueError("Expected a ClickHouse HTTP or HTTPS DSN without a query or fragment")
        try:
            from clickhouse_connect import get_client
        except ModuleNotFoundError as exc:
            if exc.name != "clickhouse_connect":
                raise
            raise ImportError("Install alpha-mind[clickhouse] to use ClickHouse") from exc

        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
        self._client = get_client(
            host=host,
            port=url.port,
            username=unquote(url.username or "default"),
            password=unquote(url.password or ""),
            database=unquote(url.path.lstrip("/")) or None,
            interface=url.scheme,
            secure=url.scheme == "https",
            autogenerate_session_id=False,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self) -> None:
        self._client.close()

    def create_intraday_tables(self) -> None:
        """Create the bar and target tables in the connected database."""
        self._client.command(_BAR_DDL)
        self._client.command(_TARGET_DDL)

    def _write_intraday(self, table, panel, mode, batch_size, **identifiers):
        if mode != "upsert":
            raise ValueError("ClickHouse intraday writes require mode='upsert'")
        batch_size = positive_bigint(batch_size, "batch_size")
        rows = intraday_storage_rows(panel, **identifiers)
        for start in range(0, rows.num_rows, batch_size):
            self._client.insert_arrow(
                table,
                rows.slice(start, batch_size),
                settings={"async_insert": 0, "insert_deduplicate": 0},
            )
        return rows.num_rows

    def write_intraday_bars(
        self, bars: TableInput, *, bar_set_id=1, mode="upsert", batch_size=100_000
    ) -> int:
        """Insert new versions of bar rows and return the number sent."""
        return self._write_intraday(
            "intraday_bar", prepare_intraday_bars(bars), mode, batch_size, bar_set_id=bar_set_id
        )

    def write_intraday_targets(
        self, targets: TableInput, *, strategy_id, bar_set_id=1, mode="upsert", batch_size=100_000
    ) -> int:
        """Insert new versions of target rows and return the number sent."""
        return self._write_intraday(
            "intraday_target",
            prepare_intraday_targets(targets),
            mode,
            batch_size,
            bar_set_id=bar_set_id,
            strategy_id=strategy_id,
        )

    def fetch_intraday_bars(self, start, end, *, bar_set_id=1) -> pa.Table:
        """Read the latest bars in an inclusive timestamp range."""
        parameters = _parameters(start, end, bar_set_id)
        query = f"SELECT {_KEY_FIELDS}, open, close {_BAR_SOURCE}"
        rows = self._client.query_arrow(query, parameters=parameters, use_strings=True)
        return sort_intraday_panel(rows.cast(BAR_SCHEMA))

    def fetch_intraday_targets(self, start, end, *, strategy_id, bar_set_id=1) -> pa.Table:
        """Read the latest target rows in an inclusive timestamp range."""
        parameters = _parameters(start, end, bar_set_id, strategy_id=strategy_id)
        query = f"SELECT {_KEY_FIELDS}, weight {_TARGET_SOURCE}"
        rows = self._client.query_arrow(query, parameters=parameters, use_strings=True)
        return sort_intraday_panel(rows.cast(TARGET_SCHEMA))

    def fetch_intraday_data(
        self, start, end, *, strategy_id, bar_set_id=1
    ) -> tuple[pa.Table, pa.Table]:
        """Read latest bars and targets for replay in one request."""
        parameters = _parameters(start, end, bar_set_id, strategy_id=strategy_id)
        query = f"""
            SELECT {_KEY_FIELDS}, open, close, toFloat64(0) AS weight, toUInt8(0) AS is_target
            {_BAR_SOURCE}
            UNION ALL
            SELECT {_KEY_FIELDS}, toFloat64(0) AS open, toFloat64(0) AS close, weight,
                   toUInt8(1) AS is_target
            {_TARGET_SOURCE}
        """
        rows = self._client.query_arrow(query, parameters=parameters, use_strings=True)
        return split_intraday_rows(rows)

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow as pa
import pytest

from alphamind.api import run_sql_intraday_backtest
from alphamind.data.engines.sqlengine.clickhouse import SqlEngine

TIMESTAMP = pa.timestamp("ns", tz="UTC")
FIRST_BAR = 1_767_000_000_000_000_001
SECOND_BAR = FIRST_BAR + 1
THIRD_BAR = SECOND_BAR + 1
CODE = "000001"


def _bars(timestamps, closes):
    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=TIMESTAMP),
            "code": [CODE] * len(timestamps),
            "open": [10.0] * len(timestamps),
            "close": closes,
        }
    )


def _targets(timestamps, weights):
    return pa.table(
        {
            "timestamp": pa.array(timestamps, type=TIMESTAMP),
            "code": [CODE] * len(timestamps),
            "weight": weights,
        }
    )


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://localhost/alpha",
        "http:///alpha",
        "http://localhost/alpha?secure=1",
        "http://localhost/alpha#fragment",
    ],
)
def test_clickhouse_intraday_requires_an_http_dsn(dsn):
    with pytest.raises(ValueError):
        SqlEngine(dsn)


@pytest.mark.parametrize("host", ["db.example", "[2001:db8::10]"], ids=["hostname", "ipv6"])
def test_clickhouse_intraday_passes_decoded_https_settings_to_driver(monkeypatch, host):
    client = Mock()
    get_client = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "clickhouse_connect", SimpleNamespace(get_client=get_client))

    with SqlEngine(f"https://trade%2Btest:test%40key@{host}:8443/intraday%5Ftest"):
        pass

    get_client.assert_called_once_with(
        host=host,
        port=8443,
        username="trade+test",
        password="test@key",
        database="intraday_test",
        interface="https",
        secure=True,
        autogenerate_session_id=False,
    )
    client.close.assert_called_once_with()


def test_clickhouse_intraday_reports_missing_optional_driver(monkeypatch):
    monkeypatch.setitem(sys.modules, "clickhouse_connect", None)

    with pytest.raises(ImportError, match=r"alpha-mind\[clickhouse\]"):
        SqlEngine("http://localhost/alpha")


@pytest.mark.integration
def test_clickhouse_intraday_upserts_are_visible_before_background_merges(clickhouse_intraday):
    sql, admin, database = clickhouse_intraday
    sql.create_intraday_tables()
    sql.create_intraday_tables()
    for table in ("intraday_bar", "intraday_target"):
        admin.command(f"SYSTEM STOP MERGES {database}.{table}")

    bars = _bars([THIRD_BAR, SECOND_BAR, FIRST_BAR, FIRST_BAR - 1], [30.0, 11.0, 100.0, 50.0])
    targets = _targets([SECOND_BAR, FIRST_BAR, FIRST_BAR - 1], [0.0, 0.5, -1.0])
    updated_bars = _bars([SECOND_BAR], [12.0])
    updated_targets = _targets([FIRST_BAR], [1.0])
    assert sql.write_intraday_bars(bars, batch_size=1) == 4
    assert sql.write_intraday_targets(targets, strategy_id=1, batch_size=1) == 3
    assert sql.write_intraday_bars(_bars([SECOND_BAR], [8.0]), bar_set_id=2) == 1
    assert (
        sql.write_intraday_targets(_targets([FIRST_BAR], [0.25]), strategy_id=1, bar_set_id=2) == 1
    )
    assert sql.write_intraday_targets(_targets([FIRST_BAR], [-0.25]), strategy_id=2) == 1
    assert sql.write_intraday_bars(updated_bars, mode="upsert") == 1
    assert sql.write_intraday_targets(updated_targets, strategy_id=1, mode="upsert") == 1
    assert sql.write_intraday_targets(_targets([FIRST_BAR], [-0.5]), strategy_id=2) == 1

    assert admin.query(
        f"SELECT count() FROM {database}.intraday_bar WHERE bar_set_id = 1 "
        f"AND timestamp_ns = {SECOND_BAR}"
    ).result_rows == [(2,)]
    assert admin.query(
        f"SELECT count() FROM {database}.intraday_target WHERE bar_set_id = 1 AND strategy_id = 1 "
        f"AND timestamp_ns = {FIRST_BAR}"
    ).result_rows == [(2,)]

    start = pa.scalar(FIRST_BAR, type=TIMESTAMP)
    end = pa.scalar(SECOND_BAR, type=TIMESTAMP)
    loaded_bars = sql.fetch_intraday_bars(start, end)
    loaded_targets = sql.fetch_intraday_targets(start, end, strategy_id=1)
    assert loaded_bars["timestamp"].type == loaded_targets["timestamp"].type == TIMESTAMP
    assert loaded_bars["timestamp"].cast(pa.int64()).to_pylist() == [FIRST_BAR, SECOND_BAR]
    assert loaded_bars["close"].to_pylist() == [100.0, 12.0]
    assert loaded_targets["timestamp"].cast(pa.int64()).to_pylist() == [FIRST_BAR, SECOND_BAR]
    assert loaded_targets["weight"].to_pylist() == [1.0, 0.0]
    assert sql.fetch_intraday_bars(start, end, bar_set_id=2)["close"].to_pylist() == [8.0]
    assert sql.fetch_intraday_targets(start, end, strategy_id=1, bar_set_id=2)[
        "weight"
    ].to_pylist() == [0.25]
    assert sql.fetch_intraday_targets(start, end, strategy_id=2)["weight"].to_pylist() == [-0.5]

    performance, positions = run_sql_intraday_backtest(
        sql, start, end, strategy_id=1, transaction_cost_bps=100
    )
    assert performance["timestamp"].cast(pa.int64()).to_pylist() == [FIRST_BAR, SECOND_BAR]
    assert performance["nav"].to_pylist() == pytest.approx([1.0, 1.19])
    assert positions["code"].to_pylist() == [CODE]

    outside = pa.scalar(THIRD_BAR + 1, type=TIMESTAMP)
    empty_bars, empty_targets = sql.fetch_intraday_data(outside, outside, strategy_id=1)
    assert empty_bars.num_rows == empty_targets.num_rows == 0
    assert empty_bars.schema == loaded_bars.schema
    assert empty_targets.schema == loaded_targets.schema
    empty_performance, empty_positions = run_sql_intraday_backtest(
        sql, outside, outside, strategy_id=1
    )
    assert empty_performance.num_rows == empty_positions.num_rows == 0
    assert empty_performance.schema == performance.schema
    assert empty_positions.schema == positions.schema


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["append", "replace"])
def test_clickhouse_intraday_requires_upsert_write_mode(clickhouse_intraday, mode):
    sql, _, _ = clickhouse_intraday
    sql.create_intraday_tables()

    with pytest.raises(ValueError, match="upsert"):
        sql.write_intraday_bars(_bars([FIRST_BAR], [10.0]), mode=mode)
    with pytest.raises(ValueError, match="upsert"):
        sql.write_intraday_targets(_targets([FIRST_BAR], [1.0]), strategy_id=1, mode=mode)

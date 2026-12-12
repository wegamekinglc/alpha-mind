import datetime as dt
import os
from contextlib import contextmanager, nullcontext
from unittest.mock import Mock
from uuid import uuid4

import pyarrow as pa
import pytest
import sqlalchemy as sa

from alphamind.api import (
    read_parquet,
    run_intraday_backtest,
    run_sql_intraday_backtest,
    write_parquet,
)
from alphamind.data.engines.sqlengine.mysql import SqlEngine as MySqlEngine
from alphamind.data.engines.sqlengine.postgres import SqlEngine as PostgresSqlEngine

TIMESTAMP = pa.timestamp("ns", tz="UTC")
FIRST_BAR = 1_767_000_000_000_000_001
SECOND_BAR = FIRST_BAR + 1
FIRST_CODE = "000001"
LIVE_MYSQL = pytest.param(
    (MySqlEngine, "ALPHAMIND_MYSQL_URI"), marks=pytest.mark.integration, id="mysql"
)
LIVE_POSTGRES = pytest.param(
    (PostgresSqlEngine, "ALPHAMIND_POSTGRES_URI"), marks=pytest.mark.integration, id="postgres"
)


def _bars(rows, *, time_type=TIMESTAMP):
    times, codes, opens, closes = zip(*rows)
    return pa.table(
        {
            "timestamp": pa.array(times, type=time_type),
            "code": codes,
            "open": opens,
            "close": closes,
        }
    )


def _targets(rows):
    times, codes, weights = zip(*rows)
    return pa.table(
        {"timestamp": pa.array(times, type=TIMESTAMP), "code": codes, "weight": weights}
    )


@contextmanager
def _isolated_intraday_sql(engine_class, env_var, tmp_path):
    if env_var is None:
        with engine_class(
            f"sqlite+pysqlite:///{tmp_path / 'intraday.sqlite'}", factor_tables=[]
        ) as sql:
            yield sql
        return

    url = os.environ.get(env_var)
    if not url:
        pytest.skip(f"requires {env_var}")
    database = f"intraday_test_{uuid4().hex}"
    admin = sa.create_engine(url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.exec_driver_sql(f"CREATE DATABASE {database}")
            try:
                isolated_url = sa.make_url(url).set(database=database)
                with engine_class(isolated_url, factor_tables=[]) as sql:
                    yield sql
            finally:
                connection.exec_driver_sql(f"DROP DATABASE {database}")
    finally:
        admin.dispose()


@pytest.fixture(
    params=[
        pytest.param((MySqlEngine, None), id="sqlite-mysql"),
        pytest.param((PostgresSqlEngine, None), id="sqlite-postgres"),
        LIVE_MYSQL,
        LIVE_POSTGRES,
    ]
)
def intraday_sql(request, tmp_path):
    engine_class, env_var = request.param
    with _isolated_intraday_sql(engine_class, env_var, tmp_path) as sql:
        yield sql


@pytest.mark.parametrize(
    "source",
    [
        "arrow-table",
        "arrow-record-batch",
        "arrow-record-batch-reader",
        "parquet",
        LIVE_MYSQL,
        LIVE_POSTGRES,
        pytest.param("clickhouse", marks=pytest.mark.integration),
    ],
)
def test_intraday_backtest_matches_expected_results_for_each_data_source(source, tmp_path, request):
    shanghai = dt.timezone(dt.timedelta(hours=8))
    signal = dt.datetime(2026, 1, 5, 9, 31, tzinfo=shanghai)
    first_fill = signal + dt.timedelta(minutes=1)
    rebalance = first_fill + dt.timedelta(minutes=1)
    next_session = signal + dt.timedelta(days=1)
    other_code = "000002"
    bars = _bars(
        [
            (next_session, other_code, 16.0, 24.0),
            (first_fill, other_code, 20.0, 16.0),
            (signal, FIRST_CODE, 5.0, 50.0),
            (rebalance, FIRST_CODE, 15.0, 18.0),
            (next_session, FIRST_CODE, 30.0, 24.0),
            (rebalance, other_code, 20.0, 16.0),
            (signal, other_code, 30.0, 20.0),
            (first_fill, FIRST_CODE, 10.0, 12.0),
        ],
        time_type=pa.timestamp("ns", tz="Asia/Shanghai"),
    )
    targets = _targets(
        [
            (first_fill, other_code, 0.5),
            (signal, other_code, 0.25),
            (first_fill, FIRST_CODE, 0.25),
            (signal, FIRST_CODE, 0.5),
        ]
    )

    if source == "arrow-record-batch":
        bars, targets = bars.to_batches()[0], targets.to_batches()[0]
    elif source == "arrow-record-batch-reader":
        bars = pa.RecordBatchReader.from_batches(bars.schema, bars.to_batches(max_chunksize=3))
        targets = pa.RecordBatchReader.from_batches(
            targets.schema, targets.to_batches(max_chunksize=3)
        )
    elif source == "parquet":
        bars_path = write_parquet(bars, tmp_path / "bars.parquet")
        targets_path = write_parquet(targets, tmp_path / "targets.parquet")
        bars, targets = read_parquet(bars_path), read_parquet(targets_path)

    if source == "clickhouse":
        sql, _, _ = request.getfixturevalue("clickhouse_intraday")
        database = nullcontext(sql)
    elif isinstance(source, str):
        database = None
    else:
        engine_class, env_var = source
        database = _isolated_intraday_sql(engine_class, env_var, tmp_path)

    if database is None:
        performance, positions = run_intraday_backtest(bars, targets, transaction_cost_bps=100)
    else:
        with database as sql:
            sql.create_intraday_tables()
            sql.write_intraday_bars(bars)
            sql.write_intraday_targets(targets, strategy_id=1)
            performance, positions = run_sql_intraday_backtest(
                sql, signal, next_session, strategy_id=1, transaction_cost_bps=100
            )

    # The first fill buys 0.05 and 0.0125 units, leaving 0.2425 in cash after fees.
    # Before the rebalance those units are worth 0.75 and 0.25, so opening NAV is 1.2425.
    # The rebalance sells 0.439375 and buys 0.37125. The new quantities carry overnight.
    nav = [1.0, 1.0425, 1.17226875, 1.54501875]
    assert performance["timestamp"].type == positions["timestamp"].type == TIMESTAMP
    assert performance["signal_timestamp"].type == TIMESTAMP
    assert performance["timestamp"].to_pylist() == [signal, first_fill, rebalance, next_session]
    assert performance["signal_timestamp"].to_pylist() == [None, signal, first_fill, None]
    assert performance["nav"].to_pylist() == pytest.approx(nav)
    assert performance["return"].to_pylist() == pytest.approx(
        [0.0, nav[1] - 1.0, nav[2] / nav[1] - 1.0, nav[3] / nav[2] - 1.0]
    )
    assert performance["turn_over"].to_pylist() == pytest.approx(
        [0.0, 0.75, 0.810625 / 1.2425, 0.0]
    )
    assert performance["transaction_cost"].to_pylist() == pytest.approx(
        [0.0, 0.0075, 0.00810625 / 1.2425, 0.0]
    )
    assert performance["leverage"].to_pylist() == pytest.approx(
        [0.0, 0.8 / nav[1], 0.86975 / nav[2], 1.2425 / nav[3]]
    )
    assert positions["timestamp"].to_pylist() == [
        first_fill,
        first_fill,
        rebalance,
        rebalance,
        next_session,
        next_session,
    ]
    assert positions["code"].to_pylist() == [FIRST_CODE, other_code] * 3
    assert positions["weight"].to_pylist() == pytest.approx(
        [
            0.6 / nav[1],
            0.2 / nav[1],
            0.37275 / nav[2],
            0.497 / nav[2],
            0.497 / nav[3],
            0.7455 / nav[3],
        ]
    )


def test_sql_intraday_fills_requires_boolean():
    engine = Mock()
    with pytest.raises(ValueError, match="return_fills"):
        run_sql_intraday_backtest(engine, FIRST_BAR, SECOND_BAR, strategy_id=1, return_fills=1)
    engine.fetch_intraday_data.assert_not_called()


@pytest.mark.parametrize("last_open", [100.0, 120.0])
def test_sql_intraday_fills_match_arrow_and_expire_at_range_end(
    intraday_sql, last_open, monkeypatch
):
    sql = intraday_sql
    third = SECOND_BAR + 1
    bars = _bars(
        [
            (time, code, last_open if (time, code) == (third, "A") else 100.0, 100.0)
            for time in (FIRST_BAR, SECOND_BAR, third)
            for code in ("B", "A")
        ]
    )
    targets = _targets([(FIRST_BAR, "A", 1.0), (SECOND_BAR, "B", 1.0), (third, "A", 1.0)])
    sql.create_intraday_tables()
    sql.write_intraday_bars(bars)
    sql.write_intraday_targets(targets, strategy_id=1)
    fetch = Mock(wraps=sql.fetch_intraday_data)
    monkeypatch.setattr(sql, "fetch_intraday_data", fetch)
    start = pa.scalar(FIRST_BAR, type=TIMESTAMP)
    for count, stop, codes in [(3, third, ["A", "A", "B"]), (2, SECOND_BAR, ["A"])]:
        end = pa.scalar(stop, type=TIMESTAMP)
        expected = run_intraday_backtest(
            bars.slice(0, 2 * count),
            targets.slice(0, count),
            transaction_cost_bps=5,
            return_fills=True,
        )
        actual = run_sql_intraday_backtest(
            sql, start, end, strategy_id=1, transaction_cost_bps=5, return_fills=True
        )
        fetch.assert_called_once_with(start, end, strategy_id=1, bar_set_id=1)
        fetch.reset_mock()
        assert len(actual) == 3
        assert all(table.equals(reference) for table, reference in zip(actual, expected))
        assert actual[2]["code"].to_pylist() == codes


def test_sql_intraday_preserves_nanoseconds_and_fills_at_the_next_open(intraday_sql):
    sql = intraday_sql
    sql.create_intraday_tables()
    sql.create_intraday_tables()
    assert set(sa.inspect(sql.engine).get_table_names()) == {
        sql.models.IntradayBar.__tablename__,
        sql.models.IntradayTarget.__tablename__,
    }
    start = pa.scalar(FIRST_BAR, type=TIMESTAMP)
    end = pa.scalar(SECOND_BAR, type=TIMESTAMP)
    before, after = FIRST_BAR - 1, SECOND_BAR + 1
    unicode_code = "𠀀" * 64
    bars = _bars(
        [
            (after, FIRST_CODE, 30.0, 35.0),
            (SECOND_BAR, "a", 100.0, 100.0),
            (SECOND_BAR, unicode_code, 101.0, 101.0),
            (SECOND_BAR, "A ", 98.0, 98.0),
            (SECOND_BAR, "A", 99.0, 99.0),
            (SECOND_BAR, FIRST_CODE, 10.0, 11.0),
            (before, FIRST_CODE, 20.0, 50.0),
            (FIRST_BAR, FIRST_CODE, 10.0, 100.0),
        ],
        time_type=pa.timestamp("ns", tz="Asia/Shanghai"),
    )
    targets = _targets(
        [
            (SECOND_BAR, FIRST_CODE, 0.0),
            (FIRST_BAR, FIRST_CODE, 0.5),
            (before, FIRST_CODE, -1.0),
            (after, FIRST_CODE, -1.0),
        ]
    )
    assert sql.write_intraday_bars(bars, batch_size=1) == 8
    assert sql.write_intraday_targets(targets, strategy_id=1, batch_size=1) == 4
    assert sql.write_intraday_bars(_bars([(SECOND_BAR, FIRST_CODE, 10.0, 5.0)]), bar_set_id=2) == 1
    assert sql.write_intraday_targets(_targets([(FIRST_BAR, FIRST_CODE, -0.5)]), strategy_id=2) == 1
    assert (
        sql.write_intraday_targets(
            _targets([(FIRST_BAR, FIRST_CODE, 0.25)]), strategy_id=1, bar_set_id=2
        )
        == 1
    )
    assert (
        sql.write_intraday_bars(_bars([(SECOND_BAR, FIRST_CODE, 10.0, 12.0)]), mode="upsert") == 1
    )
    assert (
        sql.write_intraday_targets(
            _targets([(FIRST_BAR, FIRST_CODE, 1.0)]), strategy_id=1, mode="upsert"
        )
        == 1
    )

    loaded_bars = sql.fetch_intraday_bars(start, end)
    loaded_targets = sql.fetch_intraday_targets(start, end, strategy_id=1)
    assert loaded_bars["timestamp"].type == loaded_targets["timestamp"].type == TIMESTAMP
    assert loaded_bars["timestamp"].cast(pa.int64()).to_pylist() == [
        FIRST_BAR,
        SECOND_BAR,
        SECOND_BAR,
        SECOND_BAR,
        SECOND_BAR,
        SECOND_BAR,
    ]
    assert loaded_bars["code"].to_pylist() == [FIRST_CODE, FIRST_CODE, "A", "A ", "a", unicode_code]
    assert loaded_bars["close"].to_pylist() == [100.0, 12.0, 99.0, 98.0, 100.0, 101.0]
    code_column = sql.models.IntradayBar.code
    with sql.engine.connect() as connection:
        query = sa.select(code_column).where(code_column == unicode_code)
        assert connection.execute(query).scalar_one() == unicode_code
    assert loaded_targets["timestamp"].cast(pa.int64()).to_pylist() == [FIRST_BAR, SECOND_BAR]
    assert loaded_targets["weight"].to_pylist() == [1.0, 0.0]
    assert sql.fetch_intraday_bars(start, end, bar_set_id=2)["close"].to_pylist() == [5.0]
    assert sql.fetch_intraday_targets(start, end, strategy_id=2)["weight"].to_pylist() == [-0.5]
    assert sql.fetch_intraday_targets(start, end, strategy_id=1, bar_set_id=2)[
        "weight"
    ].to_pylist() == [0.25]

    performance, positions = run_sql_intraday_backtest(
        sql, start, end, strategy_id=1, transaction_cost_bps=100
    )

    assert performance["timestamp"].cast(pa.int64()).to_pylist() == [FIRST_BAR, SECOND_BAR]
    assert performance["signal_timestamp"].cast(pa.int64()).to_pylist() == [None, FIRST_BAR]
    assert performance["turn_over"].to_pylist() == [0.0, 1.0]
    assert performance["transaction_cost"].to_pylist() == [0.0, 0.01]
    assert performance["nav"].to_pylist() == pytest.approx([1.0, 1.19])
    assert positions["timestamp"].cast(pa.int64()).to_pylist() == [SECOND_BAR]
    assert positions["code"].to_pylist() == [FIRST_CODE]
    assert positions["weight"].to_pylist() == pytest.approx([1.2 / 1.19])

    fresh, fresh_positions = run_sql_intraday_backtest(sql, end, end, strategy_id=1)
    assert fresh["nav"].to_pylist() == [1.0]
    assert fresh_positions.num_rows == 0

    empty_time = pa.scalar(after + 1, type=TIMESTAMP)
    empty, empty_positions = run_sql_intraday_backtest(sql, empty_time, empty_time, strategy_id=1)
    assert empty.num_rows == empty_positions.num_rows == 0
    assert empty.schema == performance.schema
    assert empty_positions.schema == positions.schema


def test_sql_intraday_duplicate_append_rolls_back_earlier_batches(intraday_sql):
    sql = intraday_sql
    sql.create_intraday_tables()
    sql.write_intraday_bars(_bars([(SECOND_BAR, FIRST_CODE, 10.0, 20.0)]))
    bars = _bars([(FIRST_BAR, FIRST_CODE, 10.0, 12.0), (SECOND_BAR, FIRST_CODE, 20.0, 25.0)])

    with pytest.raises(sa.exc.IntegrityError):
        sql.write_intraday_bars(bars, batch_size=1)

    stored = sql.fetch_intraday_bars(
        pa.scalar(FIRST_BAR, type=TIMESTAMP), pa.scalar(SECOND_BAR, type=TIMESTAMP)
    )
    assert stored["timestamp"].cast(pa.int64()).to_pylist() == [SECOND_BAR]
    assert stored["close"].to_pylist() == [20.0]


@pytest.fixture
def sqlite_intraday(tmp_path):
    with MySqlEngine(f"sqlite+pysqlite:///{tmp_path / 'intraday.sqlite'}", factor_tables=[]) as sql:
        sql.create_intraday_tables()
        yield sql


def test_sql_intraday_aware_bounds_empty_reads_and_fresh_positions(sqlite_intraday):
    sql = sqlite_intraday
    shanghai = dt.timezone(dt.timedelta(hours=8))
    start = dt.datetime.fromtimestamp(FIRST_BAR // 10**9, tz=shanghai)
    end = start + dt.timedelta(microseconds=1)
    sql.write_intraday_bars(_bars([(FIRST_BAR, FIRST_CODE, 10.0, 12.0)]))
    sql.write_intraday_targets(_targets([(FIRST_BAR, FIRST_CODE, 1.0)]), strategy_id=1)

    assert sql.fetch_intraday_bars(start, end)["timestamp"].cast(pa.int64()).to_pylist() == [
        FIRST_BAR
    ]
    empty_bars = sql.fetch_intraday_bars(end, end)
    empty_targets = sql.fetch_intraday_targets(start, end, strategy_id=2)
    assert empty_bars.schema == pa.schema(
        [
            ("timestamp", TIMESTAMP),
            ("code", pa.string()),
            ("open", pa.float64()),
            ("close", pa.float64()),
        ]
    )
    assert empty_targets.schema == pa.schema(
        [("timestamp", TIMESTAMP), ("code", pa.string()), ("weight", pa.float64())]
    )
    assert empty_bars.num_rows == empty_targets.num_rows == 0
    cash, positions = run_sql_intraday_backtest(sql, start, end, strategy_id=2)
    assert cash["nav"].to_pylist() == [1.0]
    assert positions.num_rows == 0


def test_sql_intraday_rejects_invalid_scope_bounds_and_write_mode(sqlite_intraday):
    sql = sqlite_intraday
    start = pa.scalar(FIRST_BAR, type=TIMESTAMP)
    end = pa.scalar(SECOND_BAR, type=TIMESTAMP)
    bars = _bars([(FIRST_BAR, FIRST_CODE, 10.0, 12.0)])
    targets = _targets([(FIRST_BAR, FIRST_CODE, 1.0)])

    with pytest.raises(ValueError):
        sql.write_intraday_bars(bars, bar_set_id=0)
    with pytest.raises(ValueError):
        sql.write_intraday_targets(targets, strategy_id=True)
    with pytest.raises(ValueError):
        sql.write_intraday_bars(bars, mode="replace")
    with pytest.raises(ValueError, match="batch_size"):
        sql.write_intraday_bars(bars, batch_size=0)
    for invalid_code in ("A" * 65, "A\x00"):
        with pytest.raises(ValueError, match="Intraday code"):
            sql.write_intraday_bars(_bars([(FIRST_BAR, invalid_code, 10.0, 12.0)]))
    with pytest.raises(ValueError):
        sql.fetch_intraday_bars(end, start)
    with pytest.raises(ValueError):
        sql.fetch_intraday_targets(dt.datetime(2026, 1, 1), end, strategy_id=1)


def test_sql_intraday_fills_on_the_next_market_bar_even_if_target_quote_is_missing(sqlite_intraday):
    sql = sqlite_intraday
    third_bar = SECOND_BAR + 1
    bars = _bars(
        [
            (FIRST_BAR, FIRST_CODE, 10.0, 10.0),
            (SECOND_BAR, "OTHER", 10.0, 10.0),
            (third_bar, FIRST_CODE, 10.0, 12.0),
        ]
    )
    sql.write_intraday_bars(bars)
    sql.write_intraday_targets(_targets([(FIRST_BAR, FIRST_CODE, 1.0)]), strategy_id=1)

    with pytest.raises(ValueError, match="Missing prices"):
        run_sql_intraday_backtest(
            sql,
            pa.scalar(FIRST_BAR, type=TIMESTAMP),
            pa.scalar(third_bar, type=TIMESTAMP),
            strategy_id=1,
        )

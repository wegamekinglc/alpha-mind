import datetime as dt

import pyarrow as pa
import pytest

from alphamind.api import read_parquet, run_intraday_backtest, write_parquet

TIMESTAMP = pa.timestamp("ns", tz="UTC")
FIRST_BAR = dt.datetime(2026, 1, 5, 9, 31, tzinfo=dt.timezone.utc)
SECOND_BAR = FIRST_BAR + dt.timedelta(minutes=1)
THIRD_BAR = SECOND_BAR + dt.timedelta(minutes=1)


def _bars(rows, *, timestamp_type=TIMESTAMP):
    schema = pa.schema(
        [
            ("timestamp", timestamp_type),
            ("code", pa.string()),
            ("open", pa.float64()),
            ("close", pa.float64()),
        ]
    )
    return pa.Table.from_pylist([dict(zip(schema.names, row)) for row in rows], schema=schema)


def _targets(rows, *, timestamp_type=TIMESTAMP):
    schema = pa.schema(
        [("timestamp", timestamp_type), ("code", pa.string()), ("weight", pa.float64())]
    )
    return pa.Table.from_pylist([dict(zip(schema.names, row)) for row in rows], schema=schema)


def test_intraday_target_fills_at_next_open_and_applies_cost():
    bars = _bars(
        [
            (SECOND_BAR, "A", 10.0, 12.0),
            (FIRST_BAR, "A", 5.0, 50.0),
        ]
    )
    targets = _targets([(FIRST_BAR, "A", 0.5)])

    performance, positions = run_intraday_backtest(bars, targets, transaction_cost_bps=100)

    assert performance["timestamp"].type == TIMESTAMP
    assert performance["signal_timestamp"].type == TIMESTAMP
    assert positions["timestamp"].type == TIMESTAMP
    assert performance["timestamp"].to_pylist() == [FIRST_BAR, SECOND_BAR]
    assert performance["signal_timestamp"].to_pylist() == [None, FIRST_BAR]
    assert performance["nav"].to_pylist() == pytest.approx([1.0, 1.095])
    assert performance["return"].to_pylist() == pytest.approx([0.0, 0.095])
    assert performance["turn_over"].to_pylist() == pytest.approx([0.0, 0.5])
    assert performance["transaction_cost"].to_pylist() == pytest.approx([0.0, 0.005])
    assert performance["leverage"].to_pylist() == pytest.approx([0.0, 0.6 / 1.095])
    assert positions["timestamp"].to_pylist() == [SECOND_BAR]
    assert positions["weight"].to_pylist() == pytest.approx([0.6 / 1.095])


def test_intraday_preserves_units_across_gaps_and_liquidates_omitted_holdings():
    shanghai = dt.timezone(dt.timedelta(hours=8))
    morning = dt.datetime(2026, 1, 5, 11, 30, tzinfo=shanghai)
    afternoon = dt.datetime(2026, 1, 5, 13, 1, tzinfo=shanghai)
    overnight = dt.datetime(2026, 1, 6, 9, 31, tzinfo=shanghai)
    switch = overnight + dt.timedelta(minutes=1)
    flatten = switch + dt.timedelta(minutes=1)
    bars = _bars(
        [
            (switch, "B", 4.0, 6.0),
            (overnight, "A", 16.0, 20.0),
            (flatten, "B", 8.0, 8.0),
            (afternoon, "A", 8.0, 10.0),
            (morning, "A", 3.0, 100.0),
            (switch, "A", 24.0, 24.0),
        ],
        timestamp_type=pa.timestamp("us", tz="Asia/Shanghai"),
    )
    targets = _targets(
        [
            (flatten, "NO_PRICE", 1.0),
            (switch, "B", 0.0),
            (morning, "A", 0.5),
            (overnight, "B", 1.0),
        ],
        timestamp_type=pa.timestamp("ms", tz="UTC"),
    )

    performance, positions = run_intraday_backtest(bars, targets)

    assert performance["timestamp"].type == TIMESTAMP
    assert performance["timestamp"].to_pylist() == [morning, afternoon, overnight, switch, flatten]
    assert performance["signal_timestamp"].to_pylist() == [None, morning, None, overnight, switch]
    # A is bought with $0.50 at $8, retained overnight, and sold at $24.
    # B is bought with the full $2.00 then sold at the next open.
    assert performance["nav"].to_pylist() == pytest.approx([1.0, 1.125, 1.75, 3.0, 4.0])
    assert performance["return"].to_pylist() == pytest.approx([0.0, 0.125, 5 / 9, 5 / 7, 1 / 3])
    assert performance["turn_over"].to_pylist() == pytest.approx([0.0, 0.5, 0.0, 1.75, 1.0])
    assert positions["timestamp"].to_pylist() == [afternoon, overnight, switch]
    assert positions["code"].to_pylist() == ["A", "A", "B"]
    assert positions["weight"].to_pylist() == pytest.approx([5 / 9, 5 / 7, 1.0])


def test_intraday_short_positions_settle_by_code_across_unsorted_bars():
    bars = _bars(
        [
            (THIRD_BAR, "A", 10.0, 12.0),
            (SECOND_BAR, "B", 2.0, 4.0),
            (FIRST_BAR, "A", 10.0, 10.0),
            (THIRD_BAR, "B", 3.0, 2.0),
            (SECOND_BAR, "A", 10.0, 8.0),
        ]
    )
    targets = _targets([(FIRST_BAR, "B", -0.5), (FIRST_BAR, "A", 1.0)])

    performance, positions = run_intraday_backtest(bars, targets)

    assert performance["nav"].to_pylist() == pytest.approx([1.0, 0.3, 1.2])
    assert performance["turn_over"].to_pylist() == pytest.approx([0.0, 1.5, 0.0])
    assert performance["leverage"].to_pylist() == pytest.approx([0.0, 6.0, 1.7 / 1.2])
    assert positions["timestamp"].to_pylist() == [SECOND_BAR, SECOND_BAR, THIRD_BAR, THIRD_BAR]
    assert positions["code"].to_pylist() == ["A", "B", "A", "B"]
    assert positions["weight"].to_pylist() == pytest.approx(
        [0.8 / 0.3, -1.0 / 0.3, 1.0, -0.5 / 1.2]
    )


def test_intraday_cash_and_empty_results_have_stable_schemas():
    performance, positions = run_intraday_backtest(
        _bars([(FIRST_BAR, "A", 10.0, 12.0)]), _targets([])
    )
    empty_performance, empty_positions = run_intraday_backtest(_bars([]), _targets([]))

    assert performance["nav"].to_pylist() == [1.0]
    assert performance["return"].to_pylist() == [0.0]
    assert performance["signal_timestamp"].to_pylist() == [None]
    assert positions.num_rows == empty_performance.num_rows == empty_positions.num_rows == 0
    assert empty_performance.schema == performance.schema
    assert empty_positions.schema == positions.schema


def test_intraday_parquet_round_trip_preserves_distinct_nanosecond_bars(tmp_path):
    first = 1_767_000_000_000_000_001
    second = first + 1
    bars = pa.table(
        {
            "timestamp": pa.array([first, second], type=TIMESTAMP),
            "code": ["A", "A"],
            "open": [10.0, 10.0],
            "close": [10.0, 12.0],
        }
    )
    targets = pa.table(
        {"timestamp": pa.array([first], type=TIMESTAMP), "code": ["A"], "weight": [1.0]}
    )
    bars_path = write_parquet(bars, tmp_path / "bars.parquet")
    targets_path = write_parquet(targets, tmp_path / "targets.parquet")

    performance, positions = run_intraday_backtest(
        read_parquet(bars_path), read_parquet(targets_path)
    )

    assert performance["timestamp"].cast(pa.int64()).to_pylist() == [first, second]
    assert performance["signal_timestamp"].cast(pa.int64()).to_pylist() == [None, first]
    assert performance["nav"].to_pylist() == pytest.approx([1.0, 1.2])
    assert positions["timestamp"].cast(pa.int64()).to_pylist() == [second]


@pytest.mark.parametrize(
    ("bar_rows", "target_rows"),
    [
        ([(FIRST_BAR, "A", 1.0, 1.0), (FIRST_BAR, "A", 2.0, 2.0)], []),
        ([(FIRST_BAR, "A", 1.0, 1.0)], [(FIRST_BAR, "A", 0.5), (FIRST_BAR, "A", 1.0)]),
        ([(FIRST_BAR, "A", 0.0, 1.0)], []),
        ([(FIRST_BAR, "A", 1.0, float("inf"))], []),
        ([(FIRST_BAR, "A", None, 1.0)], []),
        ([(FIRST_BAR, None, 1.0, 1.0)], []),
        ([(None, "A", 1.0, 1.0)], []),
        ([(FIRST_BAR, "A", 1.0, 1.0)], [(FIRST_BAR, "A", float("nan"))]),
        ([(FIRST_BAR, "A", 1.0, 1.0)], [(SECOND_BAR, "A", 1.0)]),
    ],
    ids=[
        "duplicate-bar-key",
        "duplicate-target-key",
        "zero-price",
        "infinite-price",
        "null-price",
        "null-code",
        "null-time",
        "nan-weight",
        "unmatched-target-time",
    ],
)
def test_intraday_rejects_invalid_rows(bar_rows, target_rows):
    with pytest.raises(ValueError):
        run_intraday_backtest(_bars(bar_rows), _targets(target_rows))


@pytest.mark.parametrize(
    ("timestamp", "timestamp_type"),
    [
        (FIRST_BAR.replace(tzinfo=None), pa.timestamp("ns")),
        (FIRST_BAR.date(), pa.date32()),
    ],
    ids=["naive-timestamp", "date-only"],
)
def test_intraday_requires_timezone_aware_timestamps(timestamp, timestamp_type):
    bars = _bars([(timestamp, "A", 1.0, 1.0)], timestamp_type=timestamp_type)
    with pytest.raises(ValueError):
        run_intraday_backtest(bars, _targets([]))


def test_intraday_requires_expected_columns():
    with pytest.raises(ValueError):
        run_intraday_backtest(_bars([]).drop_columns(["open"]), _targets([]))


def test_intraday_rejects_codes_with_null_dictionary_values():
    bars = _bars([(FIRST_BAR, "A", 1.0, 1.0), (SECOND_BAR, "A", 1.0, 1.0)])
    codes = pa.DictionaryArray.from_arrays(pa.array([0, 1]), pa.array(["A", None]))
    bars = bars.set_column(bars.schema.get_field_index("code"), "code", codes)

    with pytest.raises(ValueError):
        run_intraday_backtest(bars, _targets([]))


@pytest.mark.parametrize("cost_bps", [-1.0, float("nan"), float("inf")])
def test_intraday_rejects_invalid_costs(cost_bps):
    with pytest.raises(ValueError):
        run_intraday_backtest(_bars([]), _targets([]), transaction_cost_bps=cost_bps)


@pytest.mark.parametrize("second_signal", [[], [(SECOND_BAR, "A", 0.0)]], ids=["carry", "sell"])
def test_intraday_rejects_missing_prices_for_held_assets(second_signal):
    bars = _bars(
        [(FIRST_BAR, "A", 1.0, 1.0), (SECOND_BAR, "A", 1.0, 1.0), (THIRD_BAR, "B", 1.0, 1.0)]
    )

    with pytest.raises(ValueError):
        run_intraday_backtest(bars, _targets([(FIRST_BAR, "A", 1.0), *second_signal]))


def test_intraday_rejects_missing_prices_for_new_exposure():
    bars = _bars([(FIRST_BAR, "A", 1.0, 1.0), (SECOND_BAR, "B", 1.0, 1.0)])

    with pytest.raises(ValueError):
        run_intraday_backtest(bars, _targets([(FIRST_BAR, "A", 1.0)]))


def test_intraday_rejects_an_insolvent_portfolio():
    bars = _bars([(FIRST_BAR, "A", 10.0, 10.0), (SECOND_BAR, "A", 10.0, 4.0)])

    with pytest.raises(ValueError, match="NAV"):
        run_intraday_backtest(bars, _targets([(FIRST_BAR, "A", 2.0)]))

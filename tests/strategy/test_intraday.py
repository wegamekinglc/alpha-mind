import datetime as dt

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from alphamind.api import read_parquet, run_intraday_backtest, write_parquet

TIMESTAMP = pa.timestamp("ns", tz="UTC")
FIRST_BAR = dt.datetime(2026, 1, 5, 9, 31, tzinfo=dt.timezone.utc)
SECOND_BAR = FIRST_BAR + dt.timedelta(minutes=1)
THIRD_BAR = SECOND_BAR + dt.timedelta(minutes=1)
FILL_SCHEMA = pa.schema(
    [
        ("timestamp", TIMESTAMP),
        ("signal_timestamp", TIMESTAMP),
        ("code", pa.string()),
        ("fill_price", pa.float64()),
        ("quantity_delta", pa.float64()),
        ("notional_delta", pa.float64()),
        ("open_nav", pa.float64()),
        ("fee", pa.float64()),
    ]
)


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


def _assert_fill_totals(performance, fills):
    assert fills.schema == FILL_SCHEMA
    assert all(column.null_count == 0 for column in fills.columns)
    for i, timestamp in enumerate(performance["timestamp"]):
        group = fills.filter(pc.equal(fills["timestamp"], timestamp))
        turnover = performance["turn_over"][i].as_py()
        cost = performance["transaction_cost"][i].as_py()
        if not group.num_rows:
            assert turnover == cost == 0
            continue
        assert all(
            signal == performance["signal_timestamp"][i] for signal in group["signal_timestamp"]
        )
        nav = group["open_nav"][0].as_py()
        assert nav > 0 and group["open_nav"].to_pylist() == [nav] * group.num_rows
        traded = sum(abs(value) for value in group["notional_delta"].to_pylist())
        fees = sum(group["fee"].to_pylist())
        assert turnover == pytest.approx(traded / nav, rel=0, abs=1e-12)
        assert cost == pytest.approx(fees / nav, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    "last_open, open_nav, final_nav", [(100.0, 0.9995, 0.99850025), (120.0, 1.1995, 1.19830025)]
)
def test_intraday_fills_reconcile_at_the_execution_open(last_open, open_nav, final_nav):
    first = 1_767_000_000_000_000_001
    second, third = first + 1, first + 2
    bars = _bars(
        [
            (third, "B", 100, 100),
            (first, "A", 100, 100),
            (second, "B", 100, 100),
            (first, "B", 100, 100),
            (third, "A", last_open, 100),
            (second, "A", 100, 100),
        ],
        timestamp_type=pa.timestamp("ns", "Asia/Shanghai"),
    )
    targets = _targets([(second, "B", 1), (third, "A", 1), (first, "A", 1)])
    base, held = run_intraday_backtest(bars, targets, transaction_cost_bps=5)
    performance, positions, fills = run_intraday_backtest(
        bars.to_reader(max_chunksize=2),
        targets.to_batches()[0],
        transaction_cost_bps=5,
        return_fills=True,
    )

    assert performance.equals(base) and positions.equals(held)
    assert fills["timestamp"].cast(pa.int64()).to_pylist() == [second, third, third]
    assert fills["signal_timestamp"].cast(pa.int64()).to_pylist() == [first, second, second]
    assert fills["code"].to_pylist() == ["A", "A", "B"]
    sale = last_open / 100
    for field, expected in {
        "fill_price": [100.0, last_open, 100.0],
        "quantity_delta": [0.01, -0.01, open_nav / 100],
        "notional_delta": [1.0, -sale, open_nav],
        "open_nav": [1.0, open_nav, open_nav],
        "fee": [0.0005, sale * 0.0005, open_nav * 0.0005],
    }.items():
        assert fills[field].to_pylist() == pytest.approx(expected, rel=0, abs=1e-12)
    assert performance["nav"][-1].as_py() == pytest.approx(final_nav, rel=0, abs=1e-12)
    assert performance["return"][-1].as_py() == pytest.approx(
        final_nav / 0.9995 - 1, rel=0, abs=1e-12
    )
    _assert_fill_totals(performance, fills)


@pytest.mark.parametrize("price", [100.0, 49.0])
def test_intraday_fills_exclude_only_exact_zero_trades(price):
    bars = _bars([(time, "A", price, price) for time in (FIRST_BAR, SECOND_BAR, THIRD_BAR)])
    targets = _targets([(FIRST_BAR, "A", 0.5), (SECOND_BAR, "A", 0.5)])
    performance, _, fills = run_intraday_backtest(bars, targets, return_fills=True)

    assert performance["signal_timestamp"][-1].as_py() == SECOND_BAR
    if price == 100:
        assert fills["notional_delta"].to_pylist() == [0.5]
    else:
        assert fills.num_rows == 2
        assert fills["notional_delta"][1].as_py() == performance["turn_over"][2].as_py() > 0
    _assert_fill_totals(performance, fills)


def test_intraday_fills_net_reversal_and_short_cover():
    fourth = THIRD_BAR + dt.timedelta(minutes=1)
    bars = _bars([(time, "A", 100, 100) for time in (FIRST_BAR, SECOND_BAR, THIRD_BAR, fourth)])
    targets = _targets([(FIRST_BAR, "A", 0.5), (SECOND_BAR, "A", -0.5), (THIRD_BAR, "A", 0)])
    performance, _, fills = run_intraday_backtest(bars, targets, return_fills=True)
    assert fills["notional_delta"].to_pylist() == [0.5, -1.0, 0.5]
    assert fills["quantity_delta"].to_pylist() == [0.005, -0.01, 0.005]
    assert fills["fee"].to_pylist() == [0.0] * 3
    _assert_fill_totals(performance, fills)


@pytest.mark.parametrize(
    "times, signals",
    [
        ([], []),
        ([FIRST_BAR], []),
        ([FIRST_BAR], [(FIRST_BAR, "A", 1)]),
        ([FIRST_BAR, SECOND_BAR], [(FIRST_BAR, "A", 0)]),
    ],
)
def test_intraday_fills_empty_schema(times, signals):
    bars = _bars([(time, "A", 100, 100) for time in times])
    targets = _targets(signals)
    base, held = run_intraday_backtest(bars, targets, return_fills=False)
    performance, positions, fills = run_intraday_backtest(bars, targets, return_fills=True)
    assert performance.equals(base) and positions.equals(held)
    assert fills.num_rows == 0
    _assert_fill_totals(performance, fills)


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_intraday_fills_requires_boolean(value):
    with pytest.raises(ValueError, match="return_fills"):
        run_intraday_backtest(_bars([]), _targets([]), return_fills=value)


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

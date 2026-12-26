import datetime as dt
import math

import numpy as np
import pyarrow as pa
import pytest

import alphamind.api as api

NS = pa.timestamp("ns", "UTC")
DATE = pa.timestamp("us", "UTC")
DAYS = [dt.date(2026, 1, i) for i in range(5, 9)]
FILL_FIELDS = ["timestamp", "code", "notional_delta", "open_nav", "fee"]
BAR_FIELDS = ["timestamp", "return", "nav", "turn_over", "transaction_cost"]
SCHEMA = pa.schema(
    [
        ("trade_date", DATE),
        ("period_end", DATE),
        *(
            (k, pa.float64())
            for k in ("net_return", "log_return", "nav", "turn_over", "transaction_cost")
        ),
    ]
)


def replace(table, name, values):
    return table.set_column(table.schema.get_field_index(name), name, pa.array(values))


@pytest.fixture
def replay():
    times = [
        dt.datetime(2026, 1, d, h, m, tzinfo=dt.timezone(dt.timedelta(hours=8)))
        for d, h, m in [(6, 9, 31), (6, 11, 30), (6, 13, 1), (7, 9, 31), (8, 9, 31)]
    ]
    bars = pa.table(
        {
            "timestamp": times,
            "code": ["A"] * 5,
            "open": [100, 100, 120, 100, 105],
            "close": [100, 110, 120, 105, 99.75],
        }
    )
    targets = pa.table({"timestamp": times[:3], "code": ["A"] * 3, "weight": [1, 0, 1]})
    performance, _, fills = api.run_intraday_backtest(
        bars, targets, transaction_cost_bps=10, return_fills=True
    )
    periods = pa.table(
        {
            "timestamp": times,
            "trade_date": [DAYS[0]] * 3 + DAYS[1:3],
            "period_end": [DAYS[1]] * 3 + DAYS[2:],
        }
    )
    return performance, fills, periods


def test_period_report_reconciles_execution_amounts_across_breaks_and_gaps(replay):
    performance, fills, periods = replay
    book = api.intraday_period_report(
        performance.take([1, 3, 0, 4, 2]).to_reader(max_chunksize=2),
        fills.take([2, 1, 0]).to_batches()[0],
        periods.take([4, 1, 0, 3, 2]).to_reader(),
    )
    assert "intraday_period_report" in api.__all__
    assert book.schema == SCHEMA
    assert book["trade_date"].cast(pa.date32()).to_pylist() == DAYS[:-1]
    assert book["period_end"].cast(pa.date32()).to_pylist() == DAYS[1:]
    expected = [0.1978, 0.049, 1.1936077 / 1.2564922 - 1]
    for name, values in {
        "net_return": expected,
        "log_return": np.log1p(expected),
        "nav": [1.1978, 1.2564922, 1.1936077],
        "turn_over": [2.2, 1, 0],
        "transaction_cost": [0.0022, 0.001, 0],
    }.items():
        np.testing.assert_allclose(book[name], values, atol=1e-12, rtol=0)
    peer = replace(book, "net_return", [0.01, -0.01, 0.02])
    summary = api.compare_returns({"bar": book, "peer": peer})
    assert summary["periods"].to_pylist() == [3, 3]
    assert summary["total_return"][0].as_py() == pytest.approx(0.1936077, abs=1e-12)
    minimal = api.intraday_period_report(
        performance.select(BAR_FIELDS), fills.select(FILL_FIELDS), periods
    )
    assert book.equals(minimal)
    assert api.intraday_period_report(*(table.slice(0, 0) for table in replay)).equals(
        SCHEMA.empty_table()
    )


def test_period_report_uses_explicit_overnight_window_and_exact_signal_nanoseconds():
    times = pa.array([1_767_657_599_999_999_998 + i for i in range(4)], type=NS)
    bars = pa.table({"timestamp": times, "code": ["A"] * 4, "open": [1] * 4, "close": [1] * 4})
    targets = pa.table({"timestamp": times[:3], "code": ["A"] * 3, "weight": [0, 1, 0]})
    performance, _, fills = api.run_intraday_backtest(bars, targets, return_fills=True)
    periods = pa.table(
        {"timestamp": times, "trade_date": [DAYS[0]] * 4, "period_end": [DAYS[1]] * 4}
    )
    assert api.intraday_period_report(performance, fills, periods)["turn_over"].to_pylist() == [2]
    wrong = replace(fills, "signal_timestamp", times[:2])
    with pytest.raises(ValueError, match="signal_timestamp"):
        api.intraday_period_report(performance, wrong, periods)
    with pytest.raises(ValueError, match="signal_timestamp"):
        api.intraday_period_report(
            replace(
                performance, "signal_timestamp", pa.concat_arrays([pa.nulls(2, NS), times[:2]])
            ),
            wrong,
            periods,
        )


@pytest.mark.parametrize("price, weight", [(100, 0.0), (100, 0.5), (49, 0.5)])
def test_period_report_checks_trade_presence_exactly(replay, price, weight):
    periods = replay[2].slice(0, 3)
    bars = pa.table(
        {
            "timestamp": periods["timestamp"],
            "code": ["A"] * 3,
            "open": [price] * 3,
            "close": [price] * 3,
        }
    )
    targets = (
        bars.select(["timestamp", "code"])
        .slice(0, 2)
        .append_column("weight", pa.array([weight] * 2))
    )
    performance, _, fills = api.run_intraday_backtest(bars, targets, return_fills=True)
    book = api.intraday_period_report(performance, fills, periods)
    assert book["turn_over"][0].as_py() == pytest.approx(weight)
    if price == 49:
        assert 0 < performance["turn_over"][-1].as_py() < 1e-12
        with pytest.raises(ValueError, match="turn_over"):
            api.intraday_period_report(performance, fills.slice(0, 1), periods)
    else:
        with pytest.raises(ValueError, match="transaction_cost"):
            api.intraday_period_report(
                replace(performance, "transaction_cost", [0.0, 0.0, 1e-17]), fills, periods
            )


def test_period_report_rejects_scaled_first_fill_and_offsetting_bar_errors(replay):
    performance, fills, periods = replay
    scaled = fills
    for field in ("open_nav", "quantity_delta", "notional_delta", "fee"):
        scaled = replace(scaled, field, fills[field].to_numpy() * [2, 1, 1])
    close = replace(fills, "open_nav", [np.nextafter(1.0, 2.0), *fills["open_nav"].to_pylist()[1:]])
    for bad in (scaled, scaled.select(FILL_FIELDS), close):
        with pytest.raises(ValueError, match="open_nav.*2026-01-06"):
            api.intraday_period_report(performance, bad.take([2, 1, 0]), periods)
    minimal = fills.select(FILL_FIELDS)
    with pytest.raises(ValueError, match="turn_over"):
        api.intraday_period_report(
            performance, replace(minimal, "notional_delta", [1.1, -1.1, 1.1978]), periods
        )
    with pytest.raises(ValueError, match="transaction_cost"):
        api.intraday_period_report(
            performance, replace(minimal, "fee", [0.0011, 0.0011, 0.0011978]), periods
        )


def test_period_report_checks_every_fill_at_the_first_open(replay):
    performance, fills, periods = replay
    half = replace(fills.select(FILL_FIELDS).slice(0, 1), "notional_delta", [0.5])
    half = replace(half, "fee", [0.0005])
    trades = pa.concat_tables(
        [half, fills.select(FILL_FIELDS).slice(1), replace(half, "code", ["B"])]
    )
    assert api.intraday_period_report(performance, trades, periods).num_rows == 3
    for value in (None, np.inf, np.nan, np.nextafter(1.0, 2.0)):
        invalid = replace(trades, "open_nav", [*trades["open_nav"].to_pylist()[:-1], value])
        with pytest.raises(ValueError, match="open_nav.*2026-01-06"):
            api.intraday_period_report(performance, invalid, periods)


def test_period_report_validates_each_fill_and_execution_bar(replay):
    performance, fills, periods = replay
    other = replace(fills.slice(1, 1), "code", ["B"])
    for bad, field in [
        (fills.take([0, 1, 2, 1]), "duplicate"),
        (replace(fills, "timestamp", pa.array([1, 2, 3], type=NS)), "timestamp"),
        (pa.concat_tables([fills, replace(other, "open_nav", [1.1])]), "open_nav"),
        (replace(fills, "fill_price", [0, 120, 100]), "fill_price"),
        (replace(fills, "quantity_delta", [0.02, -0.01, 0.011978]), "notional_delta"),
        (replace(fills, "fee", [0.001, -0.0012, 0.0011978]), "fee"),
        (replace(fills, "notional_delta", [0.0, -1.2, 1.1978]), "notional_delta"),
        (replace(fills, "code", [1, 2, 3]), "code"),
        (fills.slice(0, 2), "turn_over"),
    ]:
        with pytest.raises(ValueError, match=field):
            api.intraday_period_report(performance, bad, periods)


def test_period_report_rejects_calendar_mismatches_and_invalid_windows(replay):
    performance, fills, periods = replay
    for bad in (
        periods.slice(1),
        periods.take([0, 0, 2, 3, 4]),
        replace(periods, "timestamp", pa.array(range(5), type=NS)),
        replace(periods, "trade_date", [DAYS[i] for i in (0, 1, 0, 1, 2)]),
        replace(periods, "period_end", [DAYS[i] for i in (1, 2, 1, 2, 3)]),
        replace(periods, "period_end", [DAYS[i] for i in (2, 2, 2, 2, 3)]),
        replace(periods, "period_end", [DAYS[i] for i in (0, 0, 0, 2, 3)]),
        replace(periods, "trade_date", [DAYS[i] for i in (1, 1, 1, 0, 2)]),
    ):
        with pytest.raises(ValueError):
            api.intraday_period_report(performance, fills, bad)
    for field in ("trade_date", "period_end"):
        for invalid in (
            periods[field].cast(pa.string()),
            periods[field].cast(pa.date64()),
            pa.array([1] * 5, type=NS),
        ):
            with pytest.raises(ValueError, match=field):
                api.intraday_period_report(performance, fills, replace(periods, field, invalid))


def test_period_report_validates_raw_schema_and_performance_before_aggregation(replay):
    performance, fills, periods = replay
    for i, table in enumerate(replay):
        for bad in (
            table.drop(["timestamp"]),
            table.append_column("timestamp", table["timestamp"]),
            replace(table, "timestamp", table["timestamp"].cast(pa.timestamp("ns"))),
            replace(table, "timestamp", pa.nulls(len(table), NS)),
        ):
            inputs = list(replay)
            inputs[i] = bad
            with pytest.raises(ValueError, match="timestamp"):
                api.intraday_period_report(*inputs)
    for field, value in [
        ("return", -1.0),
        ("nav", 2.0),
        ("turn_over", -1.0),
        ("transaction_cost", np.nan),
        ("turn_over", None),
    ]:
        bad = replace(performance, field, [value] * 5)
        with pytest.raises(ValueError):
            api.intraday_period_report(bad, fills, periods)
    with pytest.raises(TypeError, match="Arrow"):
        api.intraday_period_report(performance, fills, [])


def test_real_replay_reconciles_in_both_fill_orders():
    n = 3000
    times = [dt.datetime(2026, 1, 6, 9, m, tzinfo=dt.timezone.utc) for m in (31, 32)]
    codes = [f"{i:06d}" for i in range(n)]
    bars = pa.table(
        {
            "timestamp": [times[0]] * n + [times[1]] * n,
            "code": codes * 2,
            "open": np.ones(2 * n),
            "close": np.ones(2 * n),
        }
    )
    weights = np.r_[np.full(512, 1 / 128), np.full(n - 512, 0.0002)]
    weights[1::2] *= -1
    targets = (
        bars.select(["timestamp", "code"]).slice(0, n).append_column("weight", pa.array(weights))
    )
    perf, _, fills = api.run_intraday_backtest(
        bars, targets, transaction_cost_bps=10, return_fills=True
    )
    periods = pa.table(
        {"timestamp": times, "trade_date": [DAYS[0]] * 2, "period_end": [DAYS[1]] * 2}
    )
    exact = math.fsum(abs(x) for x in fills["notional_delta"].to_pylist())
    fees = math.fsum(fills["fee"].to_pylist())
    assert abs(exact - perf["turn_over"][1].as_py()) < 1e-14
    assert abs(fees - perf["transaction_cost"][1].as_py()) < 1e-14
    book = api.intraday_period_report(perf, fills, periods)
    reverse = fills.take(np.arange(n - 1, -1, -1))
    assert api.intraday_period_report(perf, reverse, periods).equals(book)
    np.testing.assert_allclose(book["turn_over"], [4.4976], rtol=0, atol=1e-12)
    np.testing.assert_allclose(book["transaction_cost"], [0.0044976], rtol=0, atol=1e-12)


@pytest.mark.parametrize("field", ["turn_over", "transaction_cost"])
def test_bar_reconciliation_uses_only_absolute_tolerance(replay, field):
    performance, fills, periods = replay
    values = performance[field].to_numpy().copy()
    values[1] += 1.5e-12
    with pytest.raises(ValueError, match=field):
        api.intraday_period_report(replace(performance, field, values), fills, periods)

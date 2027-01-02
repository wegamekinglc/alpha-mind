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


def _opening_example(
    opens=(100.0, 100.0, 125.0), closes=(100.0, 110.0, 125.0), weights=(1.0, 0.0), bps=10
):
    times = [
        dt.datetime(2026, 1, 6, 1, i, tzinfo=dt.timezone.utc) for i in range(31, 31 + len(opens))
    ]
    bars = pa.table(dict(timestamp=times, code=["A"] * len(times), open=opens, close=closes))
    targets = pa.table(
        dict(timestamp=times[: len(weights)], code=["A"] * len(weights), weight=weights)
    )
    perf, positions, fills = api.run_intraday_backtest(
        bars, targets, transaction_cost_bps=bps, return_fills=True
    )
    periods = pa.table(
        dict(timestamp=times, trade_date=[DAYS[0]] * len(times), period_end=[DAYS[1]] * len(times))
    )
    return perf, fills, periods, bars, positions


def test_opening_check_reconciles_scaled_fills_and_preserves_defaults():
    perf, fills, periods, bars, pos = _opening_example()
    report = api.intraday_period_report
    original = report(perf, fills, periods)
    assert original.schema == SCHEMA
    np.testing.assert_allclose(
        [original[k][0].as_py() for k in ("turn_over", "transaction_cost", "nav")],
        [2.25, 0.00225, 1.24775],
        rtol=0,
        atol=1e-12,
    )
    for trades in [
        fills,
        fills.select(FILL_FIELDS),
        fills.drop(["quantity_delta"]),
        fills.drop(["fill_price"]),
    ]:
        assert report(perf, trades, periods, bars=None, closing_positions=None).equals(original)
        checked = report(
            perf.to_reader(),
            trades.take([1, 0]).to_reader(),
            periods.to_batches()[0],
            bars=bars.take([2, 0, 1]).to_reader(max_chunksize=1),
            closing_positions=pos.to_reader(),
        )
        assert checked.equals(original)
    minimal = report(
        perf.select(BAR_FIELDS),
        fills.select(FILL_FIELDS),
        periods,
        bars=None,
        closing_positions=None,
    )
    assert minimal.equals(original)
    scaled = fills
    for field in ("quantity_delta", "notional_delta", "fee", "open_nav"):
        scaled = replace(scaled, field, fills[field].to_numpy() * [1.0, 2.0])
    assert report(perf, scaled, periods)["turn_over"][0].as_py() == 3.5
    for trades in (scaled, scaled.select(FILL_FIELDS)):
        with pytest.raises(ValueError, match="open_nav.*01:33.*2.498.*1.249"):
            report(perf, trades, periods, bars=bars, closing_positions=pos)


def test_opening_check_requires_each_execution_quote_and_exact_price():
    perf, fills, periods, bars, pos = _opening_example()
    opts = dict(bars=bars, closing_positions=pos)
    report = api.intraday_period_report
    wrong = replace(replace(fills, "fill_price", [100.0, 250.0]), "quantity_delta", [0.01, -0.005])
    assert report(perf, wrong, periods).equals(report(perf, fills, periods))
    for trades in (wrong, wrong.drop(["quantity_delta"])):
        with pytest.raises(ValueError, match="fill_price.*01:33.*A.*250.*125"):
            report(perf, trades, periods, **opts)
    for price in [np.nextafter(125.0, np.inf), 0.0, np.inf, None]:
        trades = replace(fills.drop(["quantity_delta"]), "fill_price", [100.0, price])
        with pytest.raises(ValueError, match="fill_price"):
            report(perf, trades, periods, **opts)
    with pytest.raises(ValueError, match="fill_price"):
        report(perf, fills.append_column("fill_price", fills["fill_price"]), periods, **opts)
    with pytest.raises(ValueError, match="01:32.*X"):
        report(perf, replace(fills.select(FILL_FIELDS), "code", ["X", "A"]), periods, **opts)
    with pytest.raises(ValueError, match="notional_delta"):
        report(perf, replace(fills, "quantity_delta", [0.01, -0.02]), periods, **opts)


def test_opening_check_exact_position_presence_before_leverage_tolerance():
    perf, fills, periods, bars, pos = _opening_example([1.0] * 3, [1.0] * 3, [5e-13, 0.0], 0)
    report = api.intraday_period_report
    assert report(perf, fills, periods, bars=bars, closing_positions=pos).equals(
        report(perf, fills, periods)
    )
    for p, holdings in [
        (perf, pos.slice(0, 0)),
        (perf, replace(pos, "weight", [0.0])),
        (replace(perf, "leverage", [0.0, 0.0, 0.0]), pos),
        (replace(perf, "leverage", [0.0, -5e-13, 0.0]), pos),
        (replace(perf, "leverage", [0.0, 1.0, 0.0]), pos),
        (replace(perf, "leverage", [0.0, 5e-13, 5e-13]), pos),
    ]:
        with pytest.raises(ValueError, match="leverage"):
            report(p, fills, periods, bars=bars, closing_positions=holdings)


def test_opening_check_sparse_cash_then_overnight_short():
    times = pa.array(
        [
            dt.datetime(2026, 1, d, 1, m, tzinfo=dt.timezone.utc)
            for d, m in [(6, 31), (6, 32), (6, 33), (6, 34), (7, 31), (7, 32)]
        ],
        type=NS,
    )
    bars = pa.table(
        dict(
            timestamp=times,
            code=["A", "A", "A", "C", "B", "B"],
            open=[100, 100, 125, 1, 100, 110],
            close=[100, 110, 125, 1, 100, 110],
        )
    )
    targets = pa.table(
        dict(
            timestamp=times.take([0, 1, 3, 4]),
            code=["A", "A", "B", "B"],
            weight=[1.0, 0.0, -0.5, 0.0],
        )
    )
    perf, pos, fills = api.run_intraday_backtest(
        bars, targets, return_fills=True, transaction_cost_bps=10
    )
    periods = pa.table(
        dict(
            timestamp=times,
            trade_date=[DAYS[0]] * 4 + [DAYS[1]] * 2,
            period_end=[DAYS[1]] * 4 + [DAYS[2]] * 2,
        )
    )
    np.testing.assert_allclose(
        fills["open_nav"], [1.0, 1.249, 1.24775, 1.184738625], atol=1e-12, rtol=0
    )
    report = api.intraday_period_report
    original = report(perf, fills, periods)
    bars = replace(bars, "code", bars["code"].dictionary_encode())
    assert report(perf, fills, periods, bars=bars, closing_positions=pos.take([1, 0])).equals(
        original
    )
    # Explicit zeros are cash too, and need no quote for the absent code.
    zero = pa.table(dict(timestamp=times.slice(3, 1), code=["A"], weight=[0.0]))
    assert report(
        perf, fills, periods, bars=bars, closing_positions=pa.concat_tables([pos, zero])
    ).equals(original)


@pytest.mark.parametrize("weights", [[1.0], [1.0, 0.0]])
def test_opening_check_requires_immediate_next_quote_even_without_trades(weights):
    perf, fills, periods, bars, pos = _opening_example([1.0] * 4, [1.0] * 4, weights)
    report = api.intraday_period_report
    report(perf, fills, periods, bars=bars, closing_positions=pos)
    with pytest.raises(ValueError, match="01:33.*A"):
        report(
            perf,
            fills,
            periods,
            bars=replace(bars, "code", ["A", "A", "B", "A"]),
            closing_positions=pos,
        )
    if len(weights) == 1:
        with pytest.raises(ValueError, match="01:34.*A"):
            report(
                perf,
                fills,
                periods,
                bars=replace(bars, "code", ["A", "A", "A", "B"]),
                closing_positions=pos,
            )


@pytest.mark.parametrize(
    "opens,closes,weights,expected",
    [
        ([1.0, 1.0, 1.0], [1.0, 1e8, 1e8], [1.0, 0.5], 1.0),
        ([1.0, 1.0, 1e308], [1.0, 0.5, 1.0], [1.0, 0.5], 1e308),
        ([1.0, 1.0, 1e-30], [1.0, 1e300, 1e300], [1.0, 0.5], 1e-30),
        ([1.0, 1.0, np.finfo(float).max], [1.0, 1.5, 1.0], [1.0, 0.5], np.finfo(float).max),
        ([1.0, 1.0, 5e-324], [1.0, 1e308, 5e307], [1.0, 2.0], 5e-324),
        ([1.0, 1.0, 1e160], [1.0, 1e-160, 1e160], [0.5, 0.0], 5e159),
        ([1.0, 1e-308, 0.1], [1.0, 1e-310, 0.1], [0.75, 0.0], 7.5e306),
    ],
)
def test_opening_check_stable_valuation(opens, closes, weights, expected):
    perf, fills, periods, bars, pos = _opening_example(opens, closes, weights, 0)
    assert fills["open_nav"][-1].as_py() == pytest.approx(expected, rel=1e-9, abs=0.0)
    with np.errstate(over="raise", invalid="raise"):
        result = api.intraday_period_report(perf, fills, periods, bars=bars, closing_positions=pos)
    assert result.equals(api.intraday_period_report(perf, fills, periods))


@pytest.mark.parametrize(
    "weights,rebalance,previous_close,last_close",
    [
        # The two growth contributions of 1e308 overflow together before scaling.
        ([0.5, 0.5], [0.25, 0.25], 0.5, 1.0),
        # Both signs of the price ratio overflow, but each holding is representable.
        ([-1.0, 1.0, 1.0], [-1.0, 1.0, 0.5], 0.5, 1.0),
        # The short offsets a long, even though NAV plus the short proceeds overflows.
        ([-1.0, 1.0, 1.0], [-1.0, 1.0, 0.5], 1e308, 1e308),
    ],
)
def test_opening_check_sums_extreme_positions(weights, rebalance, previous_close, last_close):
    times = pa.array([1, 2, 3], type=NS)
    n = len(weights)
    bars = pa.table(
        dict(
            timestamp=times.take(np.repeat(np.arange(3), n)),
            code=[str(i) for i in range(n)] * 3,
            open=[1.0] * (2 * n) + [1e308] * n,
            close=np.repeat([1.0, previous_close, last_close], n),
        )
    )
    targets = bars.select(["timestamp", "code"]).slice(0, 2 * n)
    targets = targets.append_column("weight", pa.array(weights + rebalance))
    perf, pos, fills = api.run_intraday_backtest(bars, targets, return_fills=True)
    assert perf["nav"][1].as_py() == previous_close
    assert fills["open_nav"][-1].as_py() == 1e308
    periods = pa.table(dict(timestamp=times, trade_date=[DAYS[0]] * 3, period_end=[DAYS[1]] * 3))
    report = api.intraday_period_report
    assert report(perf, fills, periods, bars=bars, closing_positions=pos).equals(
        report(perf, fills, periods)
    )


def test_opening_check_rejects_out_of_range_final_value():
    perf, fills, periods, bars, pos = _opening_example([1.0] * 3, [1.0] * 3, [1.0, 0.5], 0)
    bars = replace(bars, "close", [1.0, 1e-308, 1.0])
    bars = replace(bars, "open", [1.0, 1.0, 1e308])
    with np.errstate(over="raise", invalid="raise"), pytest.raises(ValueError, match="open_nav"):
        api.intraday_period_report(perf, fills, periods, bars=bars, closing_positions=pos)


def test_opening_check_validates_pairs_keys_grid_and_typed_empty_panels():
    perf, fills, periods, bars, pos = _opening_example()
    report = api.intraday_period_report
    for quotes, holdings in [
        (None, pos),
        (bars, None),
        (bars.slice(1), pos),
        (bars.take([0, 1, 2, 1]), pos),
        (bars, pos.take([0, 0])),
        (bars, replace(pos, "timestamp", pa.array([1], type=NS))),
        (replace(bars, "open", [1, 2, 0]), pos),
        (bars, replace(pos, "weight", [np.nan])),
        (replace(bars, "timestamp", bars["timestamp"].cast(pa.timestamp("us"))), pos),
    ]:
        with pytest.raises(ValueError):
            report(perf, fills, periods, bars=quotes, closing_positions=holdings)
    with pytest.raises(ValueError, match="leverage"):
        report(perf.select(BAR_FIELDS), fills, periods, bars=bars, closing_positions=pos)
    with pytest.raises(TypeError, match="Arrow"):
        report(perf, fills, periods, bars=[], closing_positions=pos)
    empty = report(
        *(t.slice(0, 0) for t in (perf, fills, periods)),
        bars=bars.slice(0, 0),
        closing_positions=pos.slice(0, 0),
    )
    assert empty.equals(SCHEMA.empty_table())

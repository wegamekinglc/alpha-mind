import datetime as dt
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

import alphamind.strategy.strategy as strategy_module
from alphamind.data.arrow import timestamp_scalar
from alphamind.data.engines.universe import Universe
from alphamind.exceptions.exceptions import PortfolioBuilderException
from alphamind.execution.pipeline import ExecutionPipeline
from alphamind.execution.targetvolexecutor import TargetVolExecutor
from alphamind.execution.thresholdexecutor import ThresholdExecutor
from alphamind.model.composer import DataMeta
from alphamind.strategy.strategy import RunningSetting, Strategy

DATES = [dt.datetime(2026, 1, 5), dt.datetime(2026, 1, 6)]
CODES = ["A", "B"]


def with_dates(columns):
    dates = pa.array(
        [timestamp_scalar(value).as_py() for value in DATES for _ in CODES],
        type=pa.timestamp("us", tz="UTC"),
    )
    return pa.table({"trade_date": dates, "code": CODES * 2, **columns})


class FakeRiskModel:
    def get_risk_profile(self, codes):
        assert isinstance(codes, pa.ChunkedArray)
        assert codes.to_pylist() == CODES
        return {"factor_cov": np.eye(1), "idsync": np.ones(2)}


class FakeEngine:
    def __init__(self):
        dates = pa.array(
            [timestamp_scalar(value).as_py() for value in DATES],
            type=pa.timestamp("us", tz="UTC"),
        )
        self.index_returns = pa.table({"trade_date": dates, "dx": [0.01, 0.02]})

    def fetch_factor_range(self, universe, formulas, dates):
        return with_dates({"x": [1.0, 2.0, 3.0, 4.0]})

    def fetch_industry_matrix_range(self, universe, dates, category, level):
        return with_dates({"industry_name": ["Bank", "Bank", "Bank", "Bank"]})

    def fetch_benchmark_range(self, dates, benchmark):
        return with_dates({"weight": [0.5, 0.5, 0.6, 0.4]})

    def fetch_risk_model_range(self, universe, dates, risk_model, model_type):
        models = {timestamp_scalar(value).as_py(): FakeRiskModel() for value in DATES}
        return models, None, with_dates({"BETA": [0.1, 0.2, 0.1, 0.2]})

    def fetch_dx_return_range(self, universe, dates, horizon, offset):
        return with_dates({"dx": np.log1p([0.01, 0.02, 0.03, -0.01])})

    def fetch_dx_return_index_range(self, benchmark, dates, horizon, offset):
        return self.index_returns


class FakeModel:
    features = ["x"]

    def predict(self, factors):
        return factors["x"].to_numpy(zero_copy_only=False) / 10.0


@pytest.fixture
def strategy(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(strategy_module, "SqlEngine", lambda url: engine)
    monkeypatch.setattr(strategy_module, "train_model", lambda *args: (FakeModel(), None))

    def portfolio(er, **options):
        weights = er / np.abs(er).sum()
        return pa.table({"weight": weights, "industry": options["industry"]}), None

    monkeypatch.setattr(strategy_module, "er_portfolio_analysis", portfolio)
    data_meta = DataMeta(
        freq="1b",
        universe=Universe("hs300"),
        batch=1,
        neutralized_risk=None,
        data_source="sqlite:///:memory:",
    )
    result = Strategy(
        SimpleNamespace(formulas=["x"]),
        data_meta,
        Universe("hs300"),
        "2026-01-05",
        "2026-01-06",
        "1b",
    )
    return result


def test_prepare_backtest_data_and_models(strategy):
    strategy.prepare_backtest_data()
    assert strategy.total_data.num_rows == 4
    assert strategy.total_data["benchmark"].to_pylist() == [1.0, 1.0, 1.0, 1.0]
    assert strategy.total_data["total"].to_pylist() == [1.0] * 4
    assert strategy.index_return.num_rows == 2

    strategy.prepare_backtest_models()
    assert len(strategy.alpha_models) == 2
    assert all(isinstance(model, FakeModel) for model in strategy.alpha_models.values())


@pytest.mark.parametrize("source", ["Forward returns", "Decision data"])
def test_prepare_rejects_duplicate_keys(strategy, monkeypatch, source):
    if source == "Forward returns":
        method = "fetch_dx_return_range"
        rows = with_dates({"dx": [0.1] * 4})
    else:
        method = "fetch_factor_range"
        rows = with_dates({"x": [0.1] * 4})
    duplicate = pa.concat_tables([rows, rows.slice(0, 1)])
    monkeypatch.setattr(strategy.engine, method, lambda *a, **kw: duplicate)
    with pytest.raises(ValueError, match=f"{source} has a duplicate key.*A"):
        strategy.prepare_backtest_data()


def test_strategy_realigns_shuffled_prices_and_interleaved_decisions(strategy, monkeypatch):
    setting = RunningSetting(bounds={})
    expected = strategy.run(setting)
    prices = strategy.engine.fetch_dx_return_range(None, None, 0, 1)
    monkeypatch.setattr(
        strategy.engine, "fetch_dx_return_range", lambda *a, **kw: prices.take([3, 1, 0, 2])
    )
    strategy.prepare_backtest_data()
    data = strategy.total_data.take([2, 0, 3, 1])
    strategy.total_data = pa.concat_tables([data.slice(0, 1), data.slice(1)])
    actual = strategy.run(setting)
    assert all(a.equals(b) for a, b in zip(actual, expected))


def test_prepare_backtest_models_with_dask_client(strategy):
    class Client:
        def map(self, function, values):
            return [function(value) for value in values]

        def gather(self, futures):
            return futures

    strategy.dask_client = Client()
    strategy.prepare_backtest_models()
    assert len(strategy.alpha_models) == 2


def test_strategy_run_returns_arrow_performance_and_positions(strategy):
    returns, positions = strategy.run(RunningSetting(bounds={}, lbound=0.0, ubound=1.0))

    assert isinstance(returns, pa.Table)
    assert isinstance(positions, pa.Table)
    assert returns.num_rows == 3
    assert positions.num_rows == 4
    assert returns["returns"].to_pylist()[0] == 0.0
    assert returns["turn_over"].to_pylist()[0] == 0.0
    assert returns["leverage"].to_pylist() == [0.0, 1.0, 1.0]
    np.testing.assert_allclose(returns["turn_over"].to_pylist()[1:], [1.0, 4.0 / 21.0])
    assert "benchmark_weight" in positions.column_names


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_strategy_preserves_position_date_type_for_other_panel_units(strategy, unit):
    strategy.prepare_backtest_data()
    data = strategy.total_data
    dates = data["trade_date"].cast(pa.timestamp(unit, tz="UTC"))
    strategy.total_data = data.set_column(
        data.schema.get_field_index("trade_date"), "trade_date", dates
    )
    _, positions = strategy.run(RunningSetting(bounds={}))
    assert positions["trade_date"].equals(data["trade_date"])


class VisibleTargetVol(TargetVolExecutor):
    def __deepcopy__(self, memo):
        return self


@pytest.mark.parametrize("use_pipeline", [False, True])
def test_strategy_updates_executor_lifecycle(strategy, use_pipeline):
    target_vol = VisibleTargetVol(window=2, target_vol=0.01)
    setting = RunningSetting(bounds={}, lbound=0.0, ubound=1.0)
    setting.executor = ExecutionPipeline([target_vol]) if use_pipeline else target_vol

    returns, _ = strategy.run(setting)

    assert len(target_vol.returns) == 2
    assert len(target_vol.leverages) == 2
    np.testing.assert_allclose(
        target_vol.returns, np.expm1(returns["returns"].to_numpy(zero_copy_only=False)[1:])
    )


def test_returns_do_not_filter_decisions(strategy, monkeypatch):
    returns = strategy.engine.fetch_dx_return_range(None, None, 0, 1)
    monkeypatch.setattr(
        strategy.engine, "fetch_dx_return_range", lambda *args, **kwargs: returns.slice(1)
    )
    strategy.prepare_backtest_data()
    assert strategy.total_data["code"].to_pylist() == CODES * 2
    with pytest.raises(ValueError, match="2026-01-05.*A"):
        strategy.run(RunningSetting(bounds={}))

    decisions = []

    def only_b(er, **options):
        decisions.append(er)
        return pa.table({"weight": [0.0, 1.0]}), None

    monkeypatch.setattr(strategy_module, "er_portfolio_analysis", only_b)
    perf, pos = strategy.run(RunningSetting(bounds={}))
    np.testing.assert_allclose(decisions, [[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_allclose(np.expm1(perf["returns"].to_numpy()), [0.0, 0.02, -0.01])
    assert pos.num_rows == 4


def test_all_cash_day_needs_no_prices_and_does_not_block_updates(strategy, monkeypatch):
    returns = strategy.engine.fetch_dx_return_range(None, None, 0, 1)
    monkeypatch.setattr(
        strategy.engine, "fetch_dx_return_range", lambda *args, **kwargs: returns.slice(2)
    )
    setting = RunningSetting(bounds={})
    executor = setting.executor = VisibleTargetVol(window=2)
    observed = []

    def choose_weights(er, **options):
        observed.append(list(executor.returns))
        weights = [0.0, 0.0] if len(observed) == 1 else [0.0, 1.0]
        return pa.table({"weight": weights}), None

    monkeypatch.setattr(strategy_module, "er_portfolio_analysis", choose_weights)
    perf, pos = strategy.run(setting)
    assert observed == [[], [0.0]]
    assert pos["dx"].null_count == 2
    np.testing.assert_allclose(np.expm1(perf["returns"].to_numpy()), [0.0, 0.0, -0.01])


def test_return_window_uses_latest_held_observation(strategy):
    day = timestamp_scalar(DATES[0]).as_py()
    early = day + dt.timedelta(days=2)
    late = day + dt.timedelta(days=4)
    prices = pa.table(
        {
            "code": ["A", "B", "C"],
            "dx": np.log1p([0.01, 0.05, 0.02]),
            "weight": [0.2, 0.3, 0.5],
            "label_end_date": [early, late, None],
        }
    )
    executed = pa.table({"code": ["B", "C", "A"], "weight": [0.75, 0.0, 0.25]})
    snapshot, ret, end = strategy._settle(day, executed, prices)
    assert end == late
    assert ret == pytest.approx(0.04)
    assert snapshot["benchmark_weight"].to_pylist() == [0.3, 0.5, 0.2]
    with pytest.raises(ValueError, match="Invalid return window end"):
        strategy._settle(early, executed, prices)


def test_aligned_settlement_skips_lookup_and_checks_held_windows(strategy, monkeypatch):
    day = timestamp_scalar(DATES[0]).as_py()
    end = day + dt.timedelta(days=1)
    prices = pa.table(
        {
            "code": ["A", "B", "C"],
            "weight": [0.25, 0.25, 0.5],
            "dx": [np.log1p(0.10), np.log1p(-0.02), None],
            "label_end_date": [end, None, day],
        }
    )
    holdings = pa.table({"code": ["A", "B", "C"], "weight": [0.5, -0.25, 0.0]})
    monkeypatch.setattr(
        strategy_module.pc, "index_in", lambda *a, **kw: pytest.fail("redundant code lookup")
    )
    snapshot, ret, realized = strategy._settle(day, holdings, prices)
    assert snapshot["dx"].equals(prices["dx"])
    assert snapshot["benchmark_weight"].equals(prices["weight"])
    assert ret == pytest.approx(0.055)
    assert realized is None
    with pytest.raises(ValueError, match="Invalid return window end"):
        strategy._settle(end, holdings, prices)


@pytest.mark.parametrize("codes, error", [(["A", "A"], "duplicate key"), (["A", None], "null key")])
def test_even_aligned_holdings_require_valid_keys(strategy, codes, error):
    rows = pa.table({"code": codes, "weight": [0.5, 0.5]})
    with pytest.raises(ValueError, match=error):
        strategy._settle(timestamp_scalar(DATES[0]).as_py(), rows, rows)


def test_missing_return_for_whole_date_reports_held_code(strategy, monkeypatch):
    monkeypatch.setattr(
        strategy.engine,
        "fetch_dx_return_range",
        lambda *args, **kwargs: with_dates({"dx": [None] * 4}),
    )
    with pytest.raises(ValueError, match="2026-01-05.*A"):
        strategy.run(RunningSetting(bounds={}))


def test_duplicate_executed_codes_cannot_double_count_returns(strategy):
    strategy.prepare_backtest_data()
    day = timestamp_scalar(DATES[0]).as_py()
    executed = pa.table({"code": ["A", "A"], "weight": [0.5, 0.5]})
    with pytest.raises(ValueError, match="duplicate key.*A"):
        strategy._settle(day, executed, strategy.total_data.slice(0, 2))


@pytest.mark.parametrize("with_price", [True, False])
def test_retained_holdings_settle_by_code_on_current_date(monkeypatch, with_price):
    strategy, days = configured_strategy(
        monkeypatch, ["AB", "BC"], [0.5] * 4, [1.0] * 4, scores=[3.0, 1.0, 1.0, 3.0]
    )
    strategy.total_data = strategy.total_data.set_column(
        strategy.total_data.schema.get_field_index("dx"),
        "dx",
        pa.array(np.log1p([0.01, 0.02, 0.04, 0.12])),
    )
    if with_price:

        def fetch(ref_date, codes, **kwargs):
            assert list(codes) == ["A"]
            return pa.table({"code": ["A"], "dx": [np.log1p(0.08)]})

        strategy.engine = SimpleNamespace(fetch_dx_return=fetch)
    setting = RunningSetting(bounds={}, rebalance_method="long_short")
    setting.executor = ThresholdExecutor(3.0, is_relative=False)
    if not with_price:
        with pytest.raises(ValueError, match="2026-01-06.*A"):
            strategy.run(setting)
        return
    perf, pos = strategy.run(setting)
    assert perf["turn_over"][2].as_py() == 0.0
    assert np.expm1(perf["returns"][2].as_py()) == pytest.approx(0.07)
    for day in days:
        assert current_weights(pos, day) == pytest.approx({"A": 0.75, "B": 0.25})
    assert pos.num_rows == 4
    assert pos.sort_by([("trade_date", "ascending"), ("code", "ascending")])["dx"][
        2
    ].as_py() == pytest.approx(np.log1p(0.08))


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("jan8", [0.03, 0.05])
def test_target_vol_only_uses_completed_windows(strategy, pipeline, jan8):
    days = [timestamp_scalar(dt.date(2026, 1, day)).as_py() for day in range(5, 10)]
    keys = {"trade_date": days, "code": ["A"] * 5}

    class CalendarEngine(FakeEngine):
        def fetch_factor_range(self, *args, **kwargs):
            return pa.table({**keys, "x": [1.0] * 5})

        def fetch_industry_matrix_range(self, *args, **kwargs):
            return pa.table({**keys, "industry_name": ["I"] * 5})

        def fetch_benchmark_range(self, *args, **kwargs):
            return pa.table({**keys, "weight": [1.0] * 5})

        def fetch_risk_model_range(self, *args, **kwargs):
            profiles = {t: SimpleNamespace(get_risk_profile=lambda codes: {}) for t in days}
            return profiles, None, pa.table({**keys, "BETA": [1.0] * 5})

        def fetch_dx_return_range(self, *args, include_label_end_date=False, **kwargs):
            result = pa.table({**keys, "dx": np.log1p([0.01, jan8, 0.02, 0.03, 0.04])})
            if include_label_end_date:
                ends = [day + dt.timedelta(days=2) for day in days]
                return result.append_column("label_end_date", pa.array(ends))
            return result

    strategy.engine = CalendarEngine()
    strategy.dates = [day.date().isoformat() for day in days]
    executor = TargetVolExecutor(window=2, target_vol=0.01)
    setting = RunningSetting(bounds={})
    setting.executor = ExecutionPipeline([executor]) if pipeline else executor
    _, positions = strategy.run(setting)
    weights = positions.sort_by("trade_date")["weight"].to_numpy()
    np.testing.assert_allclose(weights[:4], 1.0)
    assert weights[-1] == pytest.approx(0.01 / np.std([0.01, jan8], ddof=1))


def test_create_lower_and_upper_bounds():
    benchmark = np.array([0.2, 0.8])
    codes = ["A", "B"]
    lower, upper = Strategy._create_lu_bounds(RunningSetting(), codes, benchmark)
    np.testing.assert_array_equal(lower, [0.0, 0.0])
    np.testing.assert_array_equal(upper, [1.0, 1.0])

    lower, upper = Strategy._create_lu_bounds(
        RunningSetting(weights_bandwidth=0.1), codes, benchmark
    )
    np.testing.assert_allclose(lower, [0.1, 0.7])
    np.testing.assert_allclose(upper, [0.3, 0.9])

    lower, upper = Strategy._create_lu_bounds(
        RunningSetting(lbound=0.05, ubound=0.9), codes, benchmark
    )
    np.testing.assert_array_equal(lower, [0.05, 0.05])
    np.testing.assert_array_equal(upper, [0.9, 0.9])

    lower, upper = Strategy._create_lu_bounds(
        RunningSetting(lbound={"A": 0.1, "other": 0.2}, ubound={"B": 0.7}),
        codes,
        benchmark,
    )
    np.testing.assert_array_equal(lower, [0.1, 0.2])
    np.testing.assert_array_equal(upper, [1.0, 0.7])


def test_calculate_pos_falls_back_to_full_rebalance(strategy, monkeypatch):
    calls = []

    def portfolio(er, current_position=None, turn_over_target=None, **options):
        calls.append(turn_over_target)
        if turn_over_target is not None:
            raise PortfolioBuilderException("infeasible")
        return pa.table({"weight": er / er.sum()}), None

    monkeypatch.setattr(strategy_module, "er_portfolio_analysis", portfolio)
    data = with_dates({"industry_name": ["Bank"] * 4})
    setting = RunningSetting(bounds={}, turn_over_target=0.2, target_vol=0.1)
    result = strategy._calculate_pos(
        setting,
        np.array([0.4, 0.6]),
        data,
        None,
        np.array([0.5, 0.5]),
        np.zeros(2),
        np.ones(2),
        None,
        None,
    )
    assert result["weight"].to_pylist() == pytest.approx([0.4, 0.6])
    assert calls == [0.2, None]


EPSILON = 1e-6


def configured_strategy(monkeypatch, codes, benchmark_weights, exposures, *, scores=None):
    days = [timestamp_scalar(dt.datetime(2026, 1, day)).as_py() for day in (5, 6, 7)]
    days = days[: len(codes)]
    monkeypatch.setattr(strategy_module, "SqlEngine", lambda _: None)
    universe = Universe("hs300")
    result = Strategy(
        None, DataMeta("1b", universe, 1), universe, days[0].date(), days[-1].date(), "1b"
    )
    size = sum(map(len, codes))
    result.total_data = pa.table(
        {
            "trade_date": [day for day, group in zip(days, codes) for _ in group],
            "code": [code for group in codes for code in group],
            "weight": benchmark_weights,
            "BETA": exposures,
            "total": [1.0] * size,
            "industry_name": ["Bank"] * size,
            "x": scores if scores is not None else [0.0] * size,
            "dx": [0.01] * size,
        }
    )
    result.risk_models = {day: SimpleNamespace(get_risk_profile=lambda _: {}) for day in days}
    result.alpha_models = {day: FakeModel() for day in days}
    result.index_return = pa.table({"trade_date": days, "dx": [0.0] * len(days)})
    return result, days


def turnover_settings(policy, cap, **kwargs):
    from alphamind.portfolio.constraints import BoundaryType, create_box_bounds

    bounds = create_box_bounds(["BETA", "total"], BoundaryType.ABSOLUTE, 0.0, 0.0)
    if policy is not None:
        kwargs["on_infeasible"] = policy
    return RunningSetting(bounds=bounds, turn_over_target=cap, **kwargs)


def current_weights(positions, day):
    rows = positions.filter(pa.compute.equal(positions["trade_date"], day))
    return dict(zip(rows["code"].to_pylist(), rows["weight"].to_pylist()))


def test_turnover_policy_exhausted_exit_budget(monkeypatch):
    strategy, days = configured_strategy(
        monkeypatch,
        ["AB", "BC"],
        [0.5, 0.5, 0.25, 0.25],
        [1.0, -1.0, 1.0, 1.0],
        scores=[0.0, 0.0, 0.0, 1.0],
    )
    legacy = turnover_settings(None, 0.5)
    _, legacy_positions = strategy.run(legacy)
    assert current_weights(legacy_positions, days[1]) == pytest.approx(
        {"B": 0.25, "C": 0.25}, abs=EPSILON, rel=0
    )
    _, positions, diagnostics = strategy.run(
        turnover_settings("raise", 0.5), return_diagnostics=True
    )
    assert current_weights(positions, days[1]) == pytest.approx(
        {"B": 0.5, "C": 0}, abs=EPSILON, rel=0
    )
    row = diagnostics.to_pylist()[1]
    assert row["turn_over"] == pytest.approx(0.5, abs=EPSILON, rel=0)
    assert row["turn_over_applied"] and not row["retried"] and not row["turn_over_precheck_failed"]


def record_linear_solves(monkeypatch, outcomes=()):
    from alphamind.portfolio import linearbuilder

    lp, l1 = linearbuilder.LPOptimizer, linearbuilder.L1LPOptimizer
    calls = []

    def solve(optimizer, options, budget=None):
        calls.append(dict(options, budget=budget))
        outcome = outcomes[len(calls) - 1] if len(calls) <= len(outcomes) else None
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is not None:
            status, weights = outcome
            return SimpleNamespace(
                status=lambda: status, x_value=lambda: np.asarray(weights), feval=lambda: 0.0
            )
        return optimizer(**options)

    def uncapped(objective, cons_matrix, lbound, ubound):
        return solve(
            lp, dict(objective=objective, cons_matrix=cons_matrix, lbound=lbound, ubound=ubound)
        )

    def capped(**options):
        return solve(l1, options, budget=options["target_turn_over"])

    monkeypatch.setattr(linearbuilder, "LPOptimizer", uncapped)
    monkeypatch.setattr(linearbuilder, "L1LPOptimizer", capped)
    return calls


@pytest.mark.parametrize(
    "cap,net,forced,policy,budgets,turnover,solver_status,precheck",
    [
        (0.75, 1, True, "relax_turnover", [0.25, None], 1.0, None, False),
        (0.5, 1, False, "raise", [0.0], None, "infeasible", False),
        (0.5, 0.5, False, "raise", [0.0], 0.5, None, False),
        (0.5 - 0.5 * EPSILON, 0.5, False, "raise", [0.0], 0.5, None, False),
        (0.5 - 2 * EPSILON, 0.5, False, "raise", [], None, None, True),
        (0.5 - 2 * EPSILON, 0.5, False, "relax_turnover", [None], 1.5, None, True),
    ],
)
def test_turnover_policy_exit_cases(
    monkeypatch, cap, net, forced, policy, budgets, turnover, solver_status, precheck
):
    strategy, days = configured_strategy(
        monkeypatch,
        ["AB", "BC"],
        [0.5, 0.5, net / 2, net / 2],
        [1.0, -1.0, 1.0, -1.0 if forced else 1.0],
        scores=[0.0, 0.0, 0.0, 1.0],
    )
    calls = record_linear_solves(monkeypatch, [("optimal", [0.5, 0.5])])
    setting = turnover_settings(policy, cap)
    if turnover is None:
        with pytest.raises(PortfolioBuilderException, match="2026-01-06.*infeasible") as error:
            strategy.run(setting, return_diagnostics=True)
        assert error.value.trade_date == days[1]
        assert error.value.status == "infeasible"
        assert error.value.solver_status == solver_status
    else:
        _, positions, diagnostics = strategy.run(setting, return_diagnostics=True)
        row = diagnostics.to_pylist()[1]
        retried = policy == "relax_turnover"
        assert row["turn_over_limit"] == cap and row["turn_over_applied"]
        assert row["retried"] is row["turn_over_relaxed"] is retried
        assert row["turn_over_precheck_failed"] is precheck
        assert row["turn_over"] == pytest.approx(turnover, abs=EPSILON, rel=0)
        assert row["exit_turn_over"] == pytest.approx(0.5, abs=EPSILON, rel=0)
        assert row["initial_status"] == ("infeasible" if retried else "optimal")
        assert row["final_status"] == "optimal"
        expected = {"B": 0.5, "C": net - 0.5} if turnover != 1.5 else {"B": 0.0, "C": 0.5}
        assert current_weights(positions, days[1]) == pytest.approx(expected, abs=EPSILON, rel=0)
    assert [call["budget"] for call in calls] == [None, *budgets]


def test_turnover_policy_exact_exit_tolerance(monkeypatch):
    strategy, _ = configured_strategy(
        monkeypatch, ["AB", "BC"], [EPSILON, 0.5, 0.5, 0.0], [1.0, -1.0, 1.0, 1.0]
    )
    calls = record_linear_solves(
        monkeypatch, [("optimal", [EPSILON, 0.5]), ("optimal", [0.5, 0.0])]
    )
    _, _, diagnostics = strategy.run(turnover_settings("raise", 0), return_diagnostics=True)
    row = diagnostics.to_pylist()[1]
    assert row["turn_over_limit"] == 0.0
    assert row["turn_over"] == row["exit_turn_over"] == EPSILON
    assert row["turn_over_applied"] and not row["turn_over_precheck_failed"]
    assert [call["budget"] for call in calls] == [None, 0.0]


@pytest.mark.parametrize("needs_movement", [False, True])
def test_turnover_policy_zero_limit_with_same_universe(monkeypatch, needs_movement):
    closing_weights = [0.6, 0.4] if needs_movement else [0.5, 0.5]
    strategy, days = configured_strategy(
        monkeypatch, ["AB", "AB"], [0.5, 0.5, *closing_weights], [0.2, 0.5] * 2
    )
    calls = record_linear_solves(monkeypatch)
    if needs_movement:
        with pytest.raises(PortfolioBuilderException, match="2026-01-06.*infeasible") as error:
            strategy.run(turnover_settings("raise", 0))
        assert error.value.trade_date == days[1]
        assert error.value.status == error.value.solver_status == "infeasible"
    else:
        _, _, diagnostics = strategy.run(turnover_settings("raise", 0), return_diagnostics=True)
        assert diagnostics["turn_over"][1].as_py() == pytest.approx(0, abs=EPSILON, rel=0)
        assert diagnostics["turn_over_applied"].to_pylist() == [False, True]
    assert [call["budget"] for call in calls] == [None, 0.0]


def test_turnover_policy_real_retry_preserves_constraints_and_next_cap(monkeypatch):
    strategy, days = configured_strategy(
        monkeypatch, ["AB"] * 3, [0.5, 0.5, 0.6, 0.4, 0.6, 0.4], [0.2, 0.5] * 3
    )
    calls = record_linear_solves(monkeypatch)
    with pytest.raises(PortfolioBuilderException, match="2026-01-06.*infeasible") as error:
        strategy.run(turnover_settings("raise", 0.1))
    assert error.value.trade_date == days[1]
    assert error.value.status == error.value.solver_status == "infeasible"
    assert [call["budget"] for call in calls] == [None, 0.1]
    calls.clear()

    settings = turnover_settings("relax_turnover", 0.1, lbound=0.3, ubound=0.7)
    returns, positions, diagnostics = strategy.run(settings, return_diagnostics=True)
    assert [call["budget"] for call in calls] == [None, 0.1, None, 0.1]
    assert settings.executor.current_pos is None
    assert diagnostics["trade_date"].to_pylist() == days
    assert diagnostics["trade_date"].type == pa.timestamp("us", "UTC")
    assert [field.name for field in diagnostics.schema if field.nullable] == ["turn_over_limit"]
    assert diagnostics.column_names == [
        "trade_date",
        "initial_status",
        "final_status",
        "turn_over_limit",
        "turn_over_applied",
        "retried",
        "turn_over_relaxed",
        "turn_over",
        "exit_turn_over",
        "turn_over_precheck_failed",
    ]
    assert diagnostics["turn_over_limit"].to_pylist() == [0.1] * 3
    assert diagnostics["turn_over_applied"].to_pylist() == [False, True, True]
    assert diagnostics["initial_status"].to_pylist() == ["optimal", "infeasible", "optimal"]
    assert diagnostics["final_status"].to_pylist() == ["optimal"] * 3
    assert diagnostics["turn_over"].to_pylist() == pytest.approx(
        [1.0, 0.2, 0.0], abs=EPSILON, rel=0
    )
    assert (
        diagnostics["retried"].to_pylist()
        == diagnostics["turn_over_relaxed"].to_pylist()
        == [False, True, False]
    )
    for day, expected_exposure in zip(days, [0.35, 0.32, 0.32]):
        weights = np.array([current_weights(positions, day)[code] for code in "AB"])
        assert (weights >= 0.3 - EPSILON).all() and (weights <= 0.7 + EPSILON).all()
        assert weights.sum() == pytest.approx(1.0, abs=EPSILON, rel=0)
        assert weights @ [0.2, 0.5] == pytest.approx(expected_exposure, abs=EPSILON, rel=0)
    no_diagnostics = strategy.run(settings)
    assert len(no_diagnostics) == 2 and returns.equals(no_diagnostics[0])
    order = [("trade_date", "ascending"), ("code", "ascending")]
    assert positions.sort_by(order).equals(no_diagnostics[1].sort_by(order))


@pytest.mark.parametrize("status", ["optimal", "optimal_inaccurate"])
@pytest.mark.parametrize("active_eps,should_pass", [(0.25, True), (0.75, False)])
def test_turnover_policy_applies_one_total_tolerance(monkeypatch, status, active_eps, should_pass):
    strategy, days = configured_strategy(
        monkeypatch, ["AB", "BC"], [0.5, 0.5, 0.25, 0.25], [1.0, -1.0, 1.0, 1.0]
    )
    movement = active_eps * EPSILON
    candidate = [0.5 - movement / 2, movement / 2]
    calls = record_linear_solves(monkeypatch, [("optimal", [0.5, 0.5]), (status, candidate)])
    setting = turnover_settings("relax_turnover", 0.5 - 0.5 * EPSILON)
    if should_pass:
        _, _, diagnostics = strategy.run(setting, return_diagnostics=True)
        assert diagnostics["turn_over"][1].as_py() == pytest.approx(
            0.5 + movement, abs=1e-12, rel=0
        )
        assert diagnostics["final_status"][1].as_py() == status
    else:
        with pytest.raises(
            PortfolioBuilderException, match="2026-01-06.*constraint_violation"
        ) as error:
            strategy.run(setting, return_diagnostics=True)
        assert error.value.status == "constraint_violation"
        assert error.value.trade_date == days[1] and error.value.solver_status == status
    assert [call["budget"] for call in calls] == [None, 0.0]


@pytest.mark.parametrize("status", ["optimal", "optimal_inaccurate"])
@pytest.mark.parametrize(
    "probe,delta,should_pass",
    [
        ("bound", 0.0, True),
        ("bound", 0.5 * EPSILON, True),
        ("bound", 2 * EPSILON, False),
        ("exposure", 0.5 * EPSILON, True),
        ("exposure", 2 * EPSILON, False),
        ("non-finite", np.nan, False),
    ],
)
def test_turnover_policy_rejects_solver_residuals(monkeypatch, status, probe, delta, should_pass):
    from alphamind.portfolio.constraints import BoundaryType, create_box_bounds

    strategy, days = configured_strategy(monkeypatch, ["AB"] * 2, [0.5, 0.5] * 2, [1000.0, 0.0] * 2)
    if probe == "exposure":
        bounds = create_box_bounds(["BETA"], BoundaryType.ABSOLUTE, 0, 0)
        candidate = [0.5 + delta / 1000, 0.5]
    else:
        bounds = {}
        candidate = [1.0 + delta, 0.5]
    calls = record_linear_solves(monkeypatch, [("optimal", [0.5, 0.5]), (status, candidate)])
    settings = RunningSetting(bounds=bounds, on_infeasible="relax_turnover", turn_over_target=2.0)
    if should_pass:
        _, _, diagnostics = strategy.run(settings, return_diagnostics=True)
        assert diagnostics["final_status"].to_pylist() == ["optimal", status]
        assert diagnostics["retried"].to_pylist() == [False, False]
    else:
        with pytest.raises(
            PortfolioBuilderException, match="2026-01-06.*constraint_violation"
        ) as error:
            strategy.run(settings, return_diagnostics=True)
        assert error.value.status == "constraint_violation"
        assert error.value.trade_date == days[1]
        assert error.value.solver_status == status
    assert [call["budget"] for call in calls] == [None, 2.0]
    np.testing.assert_array_equal(calls[-1]["lbound"], [0, 0])
    np.testing.assert_array_equal(calls[-1]["ubound"], [1, 1])
    if probe == "exposure":
        np.testing.assert_array_equal(calls[-1]["cons_matrix"], [[1000, 0, 500, 500]])


@pytest.mark.parametrize(
    "statuses,expected_budgets,first_day",
    [
        (["infeasible", "unbounded"], [None, 0.1, None], False),
        (["infeasible_inaccurate"], [None, 0.1], False),
        (["unbounded"], [None, 0.1], False),
        (["user_limit"], [None, 0.1], False),
        (["infeasible"], [None], True),
    ],
)
def test_turnover_policy_propagates_statuses(monkeypatch, statuses, expected_budgets, first_day):
    strategy, days = configured_strategy(monkeypatch, ["AB"] * 2, [0.5] * 4, [0.2, 0.5] * 2)
    outcomes = [("optimal", [0.5, 0.5])] if not first_day else []
    outcomes.extend((status, None) for status in statuses)
    calls = record_linear_solves(monkeypatch, outcomes)
    day = days[0 if first_day else 1]
    with pytest.raises(PortfolioBuilderException, match=f"{day.date()}.*{statuses[-1]}") as error:
        strategy.run(turnover_settings("relax_turnover", 0.1))
    assert error.value.status == error.value.solver_status == statuses[-1]
    assert error.value.initial_status == statuses[0]
    assert error.value.trade_date == day
    assert [call["budget"] for call in calls] == expected_budgets


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError, PortfolioBuilderException])
def test_turnover_policy_propagates_raised_exceptions(monkeypatch, error_type):
    strategy, _ = configured_strategy(monkeypatch, ["AB"] * 2, [0.5] * 4, [0.2, 0.5] * 2)
    underlying = error_type("injected optimizer exception")
    calls = record_linear_solves(monkeypatch, [("optimal", [0.5, 0.5]), underlying])
    with pytest.raises(error_type) as error:
        strategy.run(turnover_settings("relax_turnover", 0.1))
    assert error.value is underlying
    assert [call["budget"] for call in calls] == [None, 0.1]


@pytest.mark.parametrize("cap", [0.0, 0.1])
def test_turnover_policy_legacy_diagnostics_record_actual_fallback(monkeypatch, cap):
    strategy, _ = configured_strategy(
        monkeypatch, ["AB", "BC"], [0.5, 0.5, 0.25, 0.25], [1.0, -1.0, 1.0, 1.0]
    )
    calls = record_linear_solves(
        monkeypatch,
        [("optimal", [0.5, 0.5]), ("unbounded", None), ("optimal_inaccurate", [0.2, 0.3])],
    )
    _, _, diagnostics = strategy.run(turnover_settings(None, cap), return_diagnostics=True)
    assert [call["budget"] for call in calls] == [None, cap if cap else None, None]
    row = diagnostics.to_pylist()[1]
    assert row["initial_status"] == "unbounded" and row["final_status"] == "optimal_inaccurate"
    assert row["turn_over_limit"] == cap and row["retried"]
    assert row["turn_over_applied"] is row["turn_over_relaxed"] is bool(cap)
    assert not row["turn_over_precheck_failed"]
    assert row["exit_turn_over"] == 0.5
    assert row["turn_over"] == pytest.approx(1.1, rel=0, abs=EPSILON)


@pytest.mark.parametrize("cap", [-0.1, True, np.bool_(True), np.nan, np.inf, "0.1"])
def test_turnover_policy_requires_nonnegative_finite_limit(cap):
    with pytest.raises(ValueError, match="turn_over_target"):
        RunningSetting(on_infeasible="raise", turn_over_target=cap)
    assert (
        RunningSetting(on_infeasible=None, turn_over_target=cap).more_opts["turn_over_target"]
        is cap
    )


def test_turnover_policy_rejects_unsupported_strategy_before_loading(monkeypatch):
    from alphamind.execution.thresholdexecutor import ThresholdExecutor

    with pytest.raises(ValueError, match="on_infeasible"):
        RunningSetting(on_infeasible="ignore")
    strategy, _ = configured_strategy(monkeypatch, ["AB"], [0.5, 0.5], [0.2, 0.5])
    strategy.total_data = None
    monkeypatch.setattr(
        strategy, "prepare_backtest_data", lambda: pytest.fail("unexpected data load")
    )

    seeded = RunningSetting(on_infeasible="raise")
    seeded.executor.set_current(pa.table({"code": ["A"], "weight": [1.0]}))
    other_executor = RunningSetting()
    other_executor.executor = object.__new__(ThresholdExecutor)
    other_method = RunningSetting(rebalance_method="rank", on_infeasible="raise")
    for setting, diagnostic in [(seeded, False), (other_executor, True), (other_method, False)]:
        with pytest.raises(ValueError, match="risk_neutral and an unseeded NaiveExecutor"):
            strategy.run(setting, return_diagnostics=diagnostic)


def test_turnover_policy_without_exposure_constraints_or_cap(monkeypatch):
    strategy, _ = configured_strategy(monkeypatch, ["AB"] * 2, [0.5] * 4, [0.2, 0.5] * 2)
    calls = record_linear_solves(monkeypatch)
    _, _, diagnostics = strategy.run(RunningSetting(on_infeasible="raise"), return_diagnostics=True)
    assert diagnostics["turn_over_limit"].to_pylist() == [None, None]
    assert diagnostics["turn_over_applied"].to_pylist() == [False, False]
    assert [call["budget"] for call in calls] == [None, None]

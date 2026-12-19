import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

import alphamind.api as api
from alphamind.analysis.riskanalysis import risk_analysis


def day(i):
    return dt.date(2026, 1, i)


def inputs():
    keys = {"trade_date": [day(5)] * 2 + [day(6)] * 2, "code": ["A", "B", "B", "C"]}
    positions = pa.table({**keys, "weight": [0.5, 0.5, 0.0, 1.0]})
    returns = pa.table(
        {
            **keys,
            "dx": np.log1p([0.2, -0.1, 0.2, 0.03]),
            "label_end_date": [day(6)] * 2 + [day(7)] * 2,
        }
    )
    risk = pa.table({**keys, "BETA": [1.0, 2.0, 3.0, 4.0]})
    return positions, returns, risk


def test_portfolio_report_reconciles_fees_exits_and_keyed_exposure():
    positions, returns, risk = inputs()
    result = api.portfolio_report(
        positions,
        returns.take([3, 0, 2, 1]),
        risk_table=risk.take([2, 0, 1, 3]),
        transaction_cost_bps=10,
    )
    p = result["performance"]
    np.testing.assert_allclose(p["gross_return"], [0.05, 0.03])
    np.testing.assert_allclose(p["turn_over"], [1.0, 2.0])
    np.testing.assert_allclose(p["net_return"], [0.049, 0.028])
    np.testing.assert_allclose(p["nav"], [1.049, 1.049 * 1.028])
    np.testing.assert_allclose(result["exposures"]["BETA"], [1.5, 4.0])
    a = result["attribution"]
    np.testing.assert_allclose(
        a["BETA"], np.array([1.5, 4.0]) * result["factor_returns"]["BETA"].to_numpy(), atol=1e-12
    )
    np.testing.assert_allclose(
        a["idiosyncratic"].to_numpy() + a["BETA"].to_numpy() + a["fees"].to_numpy(), p["net_return"]
    )


def test_risk_alignment_and_portfolio_exposure():
    p, r, x = inputs()
    simple = r.select(["trade_date", "code"]).append_column(
        "return", pa.array([0.2, -0.1, 0.2, 0.03])
    )
    detail, exposure = risk_analysis(p, simple.take([3, 2, 1, 0]), x.take([1, 3, 0, 2]))
    np.testing.assert_allclose(
        detail["idiosyncratic"].to_numpy() + detail["BETA"].to_numpy(), [0.1, -0.05, 0.0, 0.03]
    )
    np.testing.assert_allclose(exposure["BETA"], [1.5, 4.0])


def test_report_rejects_overlapping_or_incomplete_windows():
    p, r, _ = inputs()
    with pytest.raises(ValueError, match="overlap"):
        api.portfolio_report(p, r.set_column(3, "label_end_date", pa.array([day(7)] * 4)))
    with pytest.raises(ValueError, match="return.*A"):
        api.portfolio_report(p, r.slice(1))
    with pytest.raises(ValueError, match="NAV"):
        api.portfolio_report(p, r, transaction_cost_bps=20000)
    with pytest.raises(ValueError, match="duplicate"):
        api.portfolio_report(p, r.take([0, 0, 1, 2, 3]))
    assert api.portfolio_report(p, r.take([0, 1, 3]))["performance"].num_rows == 2


def test_rank_and_strategy_and_intraday_reports():
    schedule = pa.table({"trade_date": [day(5), day(6)], "period_end": [day(6), day(7)]})
    log = np.log1p([0.05, 0.03])
    ranked = schedule.append_column("return", pa.array(log)).append_column(
        "turn_over", pa.array([1.0, 2.0])
    )
    rank = api.return_report(ranked, source="rank", transaction_cost_bps=10)
    strategy = pa.table(
        {
            "trade_date": [day(5), day(6), day(7)],
            "returns": [0.0, *log],
            "turn_over": [0.0, 1.0, 2.0],
            "leverage": [0.0, 1.0, 1.0],
            "benchmark_returns": [0.0, 0.01, 0.02],
        }
    )
    report = api.return_report(
        strategy, source="strategy", schedule=schedule, transaction_cost_bps=10
    )
    assert report["trade_date"].equals(rank["trade_date"])
    np.testing.assert_allclose(report["nav"], rank["nav"])
    np.testing.assert_allclose(
        report["excess_return"], np.array([0.049, 0.028]) - np.expm1([0.01, 0.02])
    )
    intraday = pa.table(
        {
            "timestamp": [dt.datetime(2026, 1, 5, 10, tzinfo=dt.timezone.utc)],
            "return": [0.03],
            "transaction_cost": [0.01],
            "nav": [1.03],
            "turn_over": [1.0],
            "leverage": [1.0],
        }
    )
    assert api.return_report(intraday, source="intraday")["net_return"][0].as_py() == 0.03
    with pytest.raises(ValueError, match="already"):
        api.return_report(intraday, source="intraday", transaction_cost_bps=10)


def test_strategy_delayed_realizations_and_diagnostics_use_decision_keys():
    rows = pa.table(
        {
            "trade_date": [day(i) for i in (5, 6, 7)],
            "returns": [0.0, 0.01, 0.02],
            "turn_over": [0.0, 1.0, 2.0],
            "leverage": [0.0, 1.0, 1.0],
            "benchmark_returns": [0.0, 0.01, 0.02],
        }
    )
    windows = pa.table(
        {
            "trade_date": [day(5), day(6)],
            "period_start": [day(7), day(8)],
            "period_end": [day(7), day(8)],
        }
    )
    diagnostics = pa.table(
        {
            "trade_date": [day(6), day(5)],
            "turn_over": [2.0, 1.0],
            "exit_turn_over": [1.0, 0.0],
            "final_status": ["optimal"] * 2,
            "turn_over_relaxed": [True, False],
        }
    )
    report = api.return_report(rows, source="strategy", schedule=windows, diagnostics=diagnostics)
    assert report["turn_over_relaxed"].to_pylist() == [False, True]
    assert report["exit_turn_over"].to_pylist() == [0.0, 1.0]
    assert report["period_start"][0].as_py().day == 7
    with pytest.raises(ValueError, match="overlap"):
        api.return_report(
            rows,
            source="strategy",
            schedule=windows.set_column(2, "period_end", pa.array([day(8)] * 2)),
        )
    with pytest.raises(ValueError, match="diagnostic"):
        api.return_report(
            rows, source="strategy", schedule=windows, diagnostics=diagnostics.slice(1)
        )


def test_invalid_infinite_log_return_and_inconsistent_regression_windows():
    p, r, x = inputs()
    with pytest.raises(ValueError, match="return"):
        api.portfolio_report(p, r.set_column(2, "dx", pa.array([-np.inf, 0.0, 0.0, 0.0])))
    unmatched = r.set_column(3, "label_end_date", pa.array([day(6), day(6), day(8), day(7)]))
    assert api.portfolio_report(p, unmatched)["performance"].num_rows == 2
    with pytest.raises(ValueError, match="period_end"):
        api.portfolio_report(p, unmatched, risk_table=x)


def test_replay_uses_finite_scores_and_preserves_top_n():
    _, r, _ = inputs()
    pred = r.append_column("prediction", pa.array([None, 1.0, 2.0, 1.0]))
    assert api.replay_predictions(pred, top_n=1)["positions"]["code"].to_pylist() == ["B", "B"]
    with pytest.raises(ValueError, match="top_n"):
        api.replay_predictions(pred, top_n=2)


def test_cash_only_day_does_not_require_an_active_holding():
    p, r, _ = inputs()
    cash = p.set_column(2, "weight", pa.array([0.0] * 4))
    ledger = api.portfolio_report(cash, r)["performance"]
    assert ledger["nav"].to_pylist() == [1.0, 1.0]


def test_explicit_realization_start_must_match_selected_returns():
    p, r, _ = inputs()
    r = r.append_column("label_start", pa.array([day(6)] * 2 + [day(7)] * 2))
    schedule = pa.table(
        {
            "trade_date": [day(5), day(6)],
            "period_start": [day(6), day(8)],
            "period_end": [day(6), day(8)],
        }
    )
    r = r.set_column(3, "label_end_date", pa.array([day(6)] * 2 + [day(8)] * 2))
    with pytest.raises(ValueError, match="period_start"):
        api.portfolio_report(p, r, schedule=schedule)


def test_already_charged_rank_report_retains_gross_net_and_fee():
    positions, returns, _ = inputs()
    panel = returns.append_column("score", positions["weight"])
    schedule = pa.table({"trade_date": [day(5), day(6)], "period_end": [day(6), day(7)]})
    realized, _ = api.run_rank_backtest(panel, schedule, top_n=1, transaction_cost_bps=10)
    report = api.return_report(realized, source="rank")
    np.testing.assert_allclose(report["gross_return"], [0.2, 0.03])
    np.testing.assert_allclose(report["net_return"], [0.199, 0.028])
    np.testing.assert_allclose(report["transaction_cost"], [0.001, 0.002])
    np.testing.assert_allclose(report["nav"], [1.199, 1.199 * 1.028])
    with pytest.raises(ValueError, match="already"):
        api.return_report(realized, source="rank", transaction_cost_bps=10)
    with pytest.raises(ValueError, match="gross_return"):
        api.return_report(realized.drop(["gross_return"]), source="rank")
    with pytest.raises(ValueError, match="reconcile"):
        api.return_report(realized.set_column(2, "return", pa.array([0.0, 0.0])), source="rank")

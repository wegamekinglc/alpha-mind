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


def test_drifted_turnover_rebalances_after_returns_and_reconciles_attribution():
    keys = {"trade_date": [day(5)] * 2 + [day(6)] * 2, "code": ["A", "B"] * 2}
    ends = [day(6)] * 2 + [day(7)] * 2
    positions = pa.table({**keys, "weight": [0.5] * 4})
    returns = pa.table(
        {**keys, "dx": np.log1p([0.2, -0.2, 0.0, 0.0]), "label_start": ends, "label_end_date": ends}
    )
    risks = pa.table({**keys, "BETA": [1.0, 2.0] * 2})
    base = api.portfolio_report(positions, returns, turnover_basis="drifted")
    np.testing.assert_allclose(base["performance"]["turn_over"], [1.0, 0.2])
    result = api.portfolio_report(
        positions.to_reader(),
        returns.take([1, 3, 2, 0]).to_reader(),
        risk_table=risks.take([3, 0, 1, 2]).to_reader(),
        turnover_basis="drifted",
        transaction_cost_bps=10,
    )
    performance = result["performance"]
    np.testing.assert_allclose(performance["turn_over"], [1.0, 0.2 / 0.999], atol=1e-12, rtol=0)
    np.testing.assert_allclose(performance["nav"], [0.999, 0.9988], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["exposures"]["BETA"], [1.5, 1.5])
    attribution = result["attribution"]
    np.testing.assert_allclose(
        sum(attribution[key].to_numpy() for key in ("BETA", "idiosyncratic", "fees")),
        performance["net_return"],
        atol=1e-12,
        rtol=0,
    )


def test_drifted_replay_carries_positions_across_folds_and_resets_each_trial_and_path():
    predictions = pa.table(
        {
            "trade_date": [day(5), day(6)] * 3,
            "code": list("ABAAAB"),
            "trial_id": ["a"] * 4 + ["b"] * 2,
            "path_id": [0, 0, 1, 1, 0, 0],
            "fold_id": [0, 1] * 3,
            "prediction": [1.0] * 6,
            "dx": [0.0] * 6,
            "label_end_date": [day(6), day(7)] * 3,
        }
    ).take([4, 3, 1, 2, 5, 0])
    options = dict(top_n=1, transaction_cost_bps=10)
    replay = api.replay_predictions(predictions.to_reader(), turnover_basis="drifted", **options)
    assert replay["positions"]["code"].to_pylist() == list("ABAAAB")
    report = replay["performance"]
    assert report["trial_id"].to_pylist() == list("aaaabb")
    assert report["path_id"].to_pylist() == [0, 0, 1, 1, 0, 0]
    switch = 1 + 1 / 0.999
    np.testing.assert_allclose(report["turn_over"], [1, switch, 1, 0.001 / 0.999, 1, switch])
    np.testing.assert_allclose(report["nav"], [0.999, 0.997001, 0.999, 0.998999, 0.999, 0.997001])
    default = api.replay_predictions(predictions, **options)
    snapshot = api.replay_predictions(predictions, turnover_basis="snapshot", **options)
    assert all(default[k].equals(snapshot[k]) for k in default)
    np.testing.assert_allclose(default["performance"]["turn_over"], [1, 2, 1, 0, 1, 2])
    with pytest.raises(ValueError, match="duplicate"):
        api.replay_predictions(predictions.drop(["path_id"]), turnover_basis="drifted", **options)


@pytest.mark.parametrize("key", ["trial_id", "path_id"])
def test_drifted_replay_rejects_nan_path_identifiers_only_in_new_mode(key):
    _, returns, _ = inputs()
    predictions = returns.take([1, 2]).append_column(key, pa.array([np.nan] * 2))
    predictions = predictions.append_column("prediction", pa.array([1.0, 1.0]))
    for options in ({}, {"turnover_basis": "snapshot"}):
        report = api.replay_predictions(predictions, top_n=1, **options)
        assert report["performance"]["turn_over"].to_pylist() == [1, 1]
    with pytest.raises(ValueError, match=key):
        api.replay_predictions(predictions, top_n=1, turnover_basis="drifted")


def test_drifted_turnover_includes_exits_into_cash_with_missing_unheld_return():
    positions = pa.table(
        {
            "trade_date": [day(5), day(6), day(7)],
            "code": list("AAB"),
            "weight": [1.0, 0.0, 1.0],
            "dx": [0.0, None, 0.0],
            "label_end_date": [day(6), day(7), day(8)],
        }
    )
    report = api.portfolio_report(positions, transaction_cost_bps=10, turnover_basis="drifted")
    np.testing.assert_allclose(report["performance"]["turn_over"], [1, 1 / 0.999, 1])
    np.testing.assert_allclose(report["performance"]["nav"], [0.999, 0.998, 0.997002])
    assert report["positions"]["contribution"].to_pylist() == [0.0] * 3


@pytest.mark.parametrize(
    "options",
    [{}, {"turnover_basis": "snapshot"}, {"turnover_basis": "drifted"}],
    ids=["default", "snapshot", "drifted"],
)
def test_all_cash_accepts_null_typed_returns_without_changing_position_schema(options):
    cash = pa.table(
        {
            "trade_date": [day(5)],
            "code": ["A"],
            "weight": [0.0],
            "dx": [None],
            "label_end_date": [day(6)],
        }
    )
    result = api.portfolio_report(cash, **options)
    assert result["positions"]["dx"].type == pa.null()
    assert result["positions"]["contribution"].to_pylist() == [0.0]
    assert result["performance"]["nav"].to_pylist() == [1.0]


def test_null_typed_returns_are_invalid_for_selected_holdings_and_regression_rows():
    positions, returns, risk = inputs()
    returns = returns.set_column(2, "dx", pa.nulls(len(returns)))
    predictions = returns.append_column("prediction", positions["weight"])
    with pytest.raises(ValueError, match="Missing return.*A"):
        api.replay_predictions(predictions, top_n=1)
    cash = positions.set_column(2, "weight", pa.repeat(0.0, len(positions)))
    with pytest.raises(ValueError, match="complete regression universe"):
        api.portfolio_report(cash, returns, risk_table=risk)


def test_drifted_validation_does_not_change_snapshot_period_or_cost_rules():
    positions, returns, _ = inputs()
    gap = pa.table({"trade_date": [day(5), day(7)], "period_end": [day(6), day(8)]})
    delayed = gap.append_column("period_start", gap["period_end"])
    holdings = pa.table(
        {"trade_date": gap["trade_date"], "code": ["A"] * 2, "weight": [1.0] * 2, "dx": [0.0] * 2}
    )
    wipe = holdings.slice(0, 1).set_column(3, "dx", pa.array([np.log(2)]))
    split = returns.slice(0, 2).append_column("label_start", pa.array([day(6), day(7)]))
    split = split.set_column(3, "label_end_date", pa.array([day(7)] * 2))
    for table, kwargs, field in [
        (holdings, dict(schedule=gap), "period_end"),
        (holdings, dict(schedule=delayed), "period_start"),
        (positions.slice(0, 2), dict(returns=split), "label_start"),
        (wipe, dict(schedule=gap.slice(0, 1), transaction_cost_bps=10000), "NAV"),
    ]:
        default = api.portfolio_report(table, **kwargs)
        snapshot = api.portfolio_report(table, turnover_basis="snapshot", **kwargs)
        assert all(default[k].equals(snapshot[k]) for k in default)
        with pytest.raises(ValueError, match=field):
            api.portfolio_report(table, turnover_basis="drifted", **kwargs)


def test_drifted_label_start_checks_only_held_and_regression_rows():
    positions, returns, risk = inputs()
    returns = returns.append_column("label_start", pa.array([day(6), day(6), None, day(7)]))
    options = dict(turnover_basis="drifted")
    api.portfolio_report(positions, returns, **options)
    with pytest.raises(ValueError, match="label_start"):
        api.portfolio_report(positions, returns, risk_table=risk, **options)
    for start in (None, day(5), day(7)):
        invalid = returns.set_column(4, "label_start", pa.array([start, start, None, day(7)]))
        with pytest.raises(ValueError, match="label_start"):
            api.portfolio_report(positions, invalid, **options)
    with pytest.raises(ValueError, match="turnover_basis"):
        api.portfolio_report(positions, returns, turnover_basis="other")
    with pytest.raises(ValueError, match="turnover_basis"):
        api.replay_predictions(
            returns.append_column("prediction", positions["weight"]),
            top_n=1,
            turnover_basis="other",
        )


def test_drifted_keys_align_mixed_timestamp_units_and_keep_decision_precision():
    positions, returns, risks = inputs()
    positions = positions.set_column(
        0, "trade_date", positions["trade_date"].cast(pa.timestamp("s"))
    )
    result = api.portfolio_report(
        positions, returns, risk_table=risks.to_reader(), turnover_basis="drifted"
    )
    for name in ("performance", "positions"):
        assert result[name]["trade_date"].type == pa.timestamp("s", "UTC")
    assert result["performance"]["period_end"].type == pa.timestamp("us", "UTC")
    np.testing.assert_allclose(result["performance"]["nav"], [1.05, 1.05 * 1.03])


def test_drifted_invalid_fields_name_the_key_or_column():
    positions, returns, risks = inputs()
    options = dict(turnover_basis="drifted")
    with pytest.raises(ValueError, match="code"):
        api.portfolio_report(positions, returns, risk_table=risks.drop(["code"]), **options)
    with pytest.raises(ValueError, match="label_end_date"):
        api.portfolio_report(
            positions, returns.append_column("label_end_date", returns["label_end_date"]), **options
        )
    with pytest.raises(ValueError, match="code"):
        api.portfolio_report(
            positions.set_column(1, "code", pa.array(["", "B", "B", "C"])), returns, **options
        )
    for bps in (None, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="transaction_cost_bps"):
            api.portfolio_report(positions, returns, transaction_cost_bps=bps, **options)


def test_drifted_replay_ranks_by_key_values_and_preserves_arrow_key_types():
    _, returns, _ = inputs()
    predictions = returns.set_column(0, "trade_date", returns["trade_date"].cast(pa.timestamp("s")))
    predictions = predictions.set_column(
        1, "code", pa.DictionaryArray.from_arrays([0, 1, 2, 3], ["A", "B", "B", "C"])
    )
    predictions = predictions.append_column("trial_id", pa.array(["T"] * 4).dictionary_encode())
    predictions = predictions.append_column("prediction", pa.array([0.0, 2.0, 1.0, 1.0]))
    predictions = predictions.append_column("weight", pa.array([0.25] * 4))
    report = api.replay_predictions(
        predictions.take([3, 1, 0, 2]), top_n=1, turnover_basis="drifted"
    )
    holdings = report["positions"]
    assert holdings["code"].type == predictions["code"].type
    assert holdings["code"].to_pylist() == ["B", "B"]
    assert holdings["weight"].to_pylist() == [1.0, 1.0]
    for table in report.values():
        assert table["trade_date"].type == pa.timestamp("s", "UTC")
        assert table["trial_id"].type == predictions["trial_id"].type
        assert table["trial_id"].to_pylist() == ["T", "T"]


def _daily_panel(codes, **columns):
    return pa.table(
        {
            "trade_date": [day(5), day(6)],
            "label_end_date": [day(6), day(7)],
            "code": codes,
            "prediction": [1.0, 1.0],
            "dx": [0.0, 0.0],
            **columns,
        }
    )


@pytest.mark.parametrize(
    "options", [{}, {"turnover_basis": "snapshot"}, {"turnover_basis": "drifted"}]
)
@pytest.mark.parametrize("field", ["path_id", "trial_id", "code"])
def test_signed_zero_is_one_key_across_folds(field, options):
    panel = _daily_panel(
        ["A", "A"],
        trade_date=[day(5)] * 2,
        label_end_date=[day(6)] * 2,
        fold_id=[0, 1],
        dx=np.log1p([0.1, -0.1]),
        **{field: [0.0, -0.0]},
    )
    for rows in (panel, panel.take([1, 0])):
        with pytest.raises(ValueError, match="duplicate"):
            api.replay_predictions(rows, top_n=1, **options)


@pytest.mark.parametrize("source", ["Holdings", "Returns", "Risks"])
def test_snapshot_rejects_duplicate_signed_zero_codes_before_joining(source):
    panel = _daily_panel(
        np.array([0.0, -0.0], dtype=np.float32),
        trade_date=[day(5)] * 2,
        label_end_date=[day(6)] * 2,
        weight=[1.0, 1.0],
    )
    for rows in (panel, panel.take([1, 0])):
        valid = rows.slice(0, 1)
        risks = rows.select(["trade_date", "code"]).append_column("BETA", pa.array([1.0, 2.0]))
        with pytest.raises(ValueError, match=f"{source} has a duplicate"):
            api.portfolio_report(
                rows if source == "Holdings" else valid,
                rows if source == "Returns" else valid,
                risk_table=risks if source == "Risks" else None,
            )


def test_snapshot_preserves_valid_signed_zero_keys_across_folds():
    codes = np.array([-0.0, 0.0], dtype=np.float32)
    panel = _daily_panel(codes, trial_id=[-0.0, 0.0], path_id=[1, 1], fold_id=[0, 1])
    for options in ({}, {"turnover_basis": "snapshot"}):
        report = api.replay_predictions(panel.take([1, 0]), top_n=1, **options)
        assert report["performance"]["turn_over"].to_pylist() == [1, 0]
        for table in report.values():
            assert table["trial_id"].type == pa.float64()
            assert np.signbit(table["trial_id"].to_numpy()).all()
        assert report["positions"]["code"].type == pa.float32()
        assert np.signbit(report["positions"]["code"].to_numpy()).tolist() == [True, False]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("options", [{}, {"turnover_basis": "snapshot"}])
@pytest.mark.parametrize("source", ["separate", "replay"])
@pytest.mark.parametrize("first,second", [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0)])
def test_snapshot_retains_zero_code_when_another_security_is_replaced(
    dtype, options, source, first, second
):
    returns = pa.table(
        {
            "trade_date": [day(5)] * 2 + [day(6)] * 2,
            "code": np.array([0.0, 1.0, 0.0, 2.0], dtype=dtype),
            "label_end_date": [day(6)] * 2 + [day(7)] * 2,
            "dx": [0.0] * 4,
        }
    )
    codes = np.array([first, 1.0, second, 2.0], dtype=dtype)
    panel = returns.set_column(1, "code", pa.array(codes))
    order = [3, 1, 2, 0]
    fees = dict(transaction_cost_bps=10, **options)
    if source == "separate":
        targets = panel.select(["trade_date", "code"]).append_column("weight", pa.array([0.5] * 4))
        report = api.portfolio_report(targets.take(order), returns.take([2, 0, 3, 1]), **fees)
    else:
        scores = panel.append_column("prediction", pa.array([1.0] * 4))
        scores = scores.append_column("fold_id", pa.array([0, 0, 1, 1]))
        report = api.replay_predictions(scores.take(order), top_n=2, **fees)

    actual = report["positions"]["code"]
    assert actual.type == panel["code"].type
    assert actual.to_numpy().tobytes() == codes.tobytes()
    # Keep half in code zero, sell half in code 1 and buy half in code 2.
    book = report["performance"]
    np.testing.assert_allclose(book["turn_over"], [1.0, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(book["transaction_cost"], [0.001, 0.001], rtol=0, atol=1e-12)
    np.testing.assert_allclose(book["nav"], [0.999, 0.998001], rtol=0, atol=1e-12)


def test_snapshot_preserves_label_precision_when_aligning_float_codes():
    ends = pa.array([day(6), day(7)]).cast(pa.timestamp("s"))
    panel = _daily_panel([-0.0, 0.0], weight=[1.0, 1.0], label_end_date=ends)
    report = api.portfolio_report(panel)
    assert report["positions"]["label_end_date"].type == pa.timestamp("s", "UTC")


def test_drifted_numeric_code_zero_is_not_an_exit_and_reentry():
    panel = _daily_panel([0.0, -0.0], weight=[1.0, 1.0])
    result = api.portfolio_report(panel, turnover_basis="drifted", transaction_cost_bps=10)
    performance = result["performance"]
    np.testing.assert_allclose(performance["turn_over"], [1, 0.001 / 0.999], rtol=0, atol=1e-12)
    np.testing.assert_allclose(performance["nav"], [0.999, 0.998999], rtol=0, atol=1e-12)


@pytest.mark.parametrize("basis", ["snapshot", "drifted"])
def test_signed_zero_aligns_across_holdings_returns_and_risks(basis):
    codes = pa.array([-0.0, 0.0], type=pa.float32())
    positions = _daily_panel(codes, weight=[1.0, 1.0]).select(["trade_date", "code", "weight"])
    returns = _daily_panel(codes.take([1, 0]))
    risks = returns.select(["trade_date", "code"]).append_column("BETA", pa.array([1.0, 2.0]))
    report = api.portfolio_report(
        positions, returns.take([1, 0]), risk_table=risks, turnover_basis=basis
    )
    assert report["positions"]["code"].type == codes.type
    assert report["security"]["code"].type == codes.type
    assert report["performance"]["turn_over"].to_pylist() == [1, 0]
    assert report["exposures"]["BETA"].to_pylist() == [1.0, 2.0]
    assert np.signbit(positions["code"].to_numpy()).tolist() == [True, False]


def test_float32_report_and_replay_keep_narrow_keys_for_grouping(monkeypatch):
    from alphamind.analysis import reporting

    validate = reporting.validate_unique_keys
    types = {}

    def record(table, keys, source):
        if "code" in keys:
            types[source] = table["code"].type
        validate(table, keys, source)

    monkeypatch.setattr(reporting, "validate_unique_keys", record)
    panel = _daily_panel(np.array([-0.0, 1.0], dtype=np.float32), weight=[1.0, 1.0])
    risks = panel.select(["trade_date", "code"]).append_column("BETA", pa.array([1.0, 2.0]))
    api.replay_predictions(panel.drop(["weight"]), top_n=1)
    api.portfolio_report(panel, panel.take([1, 0]), risk_table=risks.take([1, 0]))
    assert types == dict.fromkeys(["Predictions", "Holdings", "Returns", "Risks"], pa.float32())


@pytest.mark.parametrize("basis", ["snapshot", "drifted"])
@pytest.mark.parametrize("wide", ["holdings", "returns", "risks"])
def test_mixed_float_codes_match_exactly_across_portfolio_tables(basis, wide):
    def codes(source):
        return np.array([0.0, 1.0], dtype=np.float64 if source == wide else np.float32)

    positions = _daily_panel(codes("holdings"), weight=[1.0, 1.0])
    returns = _daily_panel(codes("returns"), dx=np.log1p([0.1, 0.2]))
    risks = _daily_panel(codes("risks"), BETA=[1.0, 2.0]).select(["trade_date", "code", "BETA"])
    report = api.portfolio_report(
        positions, returns.take([1, 0]), risk_table=risks.take([1, 0]), turnover_basis=basis
    )
    for name in ("positions", "security"):
        assert report[name]["code"].equals(positions["code"])
    np.testing.assert_allclose(report["performance"]["gross_return"], [0.1, 0.2])
    np.testing.assert_allclose(report["exposures"]["BETA"], [1.0, 2.0])

    nearby = pa.array([0.0, np.nextafter(1.0, 2.0)])
    if wide == "risks":
        with pytest.raises(ValueError, match="same rows"):
            api.portfolio_report(
                positions,
                returns,
                risk_table=risks.set_column(1, "code", nearby),
                turnover_basis=basis,
            )
    else:
        if wide == "holdings":
            positions = positions.set_column(2, "code", nearby)
        else:
            returns = returns.set_column(2, "code", nearby)
        with pytest.raises(ValueError, match="Missing return"):
            api.portfolio_report(positions, returns, turnover_basis=basis)


@pytest.mark.parametrize("dictionary", [False, True])
def test_drifted_float16_keys_rank_by_value_and_carry_across_folds(dictionary):
    def key(values):
        array = pa.array(np.array(values, dtype=np.float16))
        if dictionary:
            indices = pa.array(range(len(values)), type=pa.int8())
            return pa.DictionaryArray.from_arrays(indices, array, ordered=True)
        return array

    panel = pa.table(
        {
            "trade_date": [day(5), day(5), day(6), day(6)] + [day(5), day(6)] * 2,
            "label_end_date": [day(6), day(6), day(7), day(7)] + [day(6), day(7)] * 2,
            "code": key([0.5, 0.0, 0.5, -0.0, -1, 1, 2, 2]),
            "trial_id": key([-0.0, 0.0, 0.0, -0.0, 0, 0, 2, 2]),
            "path_id": key([0.5] * 4 + [1.25] * 4),
            "fold_id": [0, 0, 1, 1, 0, 1, 0, 1],
            "prediction": [1.0] * 8,
            "dx": [0.0] * 8,
        }
    )
    shuffled = panel.take([3, 6, 4, 2, 7, 0, 5, 1])
    report = api.replay_predictions(
        shuffled.to_reader(max_chunksize=3),
        top_n=1,
        turnover_basis="drifted",
        transaction_cost_bps=10,
    )
    for table in report.values():
        table.validate(full=True)
        for name in ("trial_id", "path_id"):
            assert table[name].type == panel[name].type
        assert table["trial_id"].to_pylist() == [0, 0, 0, 0, 2, 2]
        assert table["path_id"].to_pylist() == [0.5, 0.5] + [1.25] * 4
    assert report["positions"]["code"].type == panel["code"].type
    assert report["positions"]["code"].to_pylist() == [0, 0, -1, 1, 2, 2]
    np.testing.assert_allclose(
        report["performance"]["nav"],
        [0.999, 0.998999, 0.999, 0.997001, 0.999, 0.998999],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "holding,returns,risk",
    [(np.float16, np.float32, np.float64), (np.float64, np.float16, np.float16)],
)
def test_drifted_float16_codes_align_across_tables_without_rounding(holding, returns, risk):
    positions, outcomes, risks = inputs()
    codes = [0.0, 2**-24, 2**-24, 65504.0]
    other = [-0.0, *codes[1:]]
    positions = positions.set_column(1, "code", pa.array(np.array(codes, dtype=holding)))
    outcomes = outcomes.set_column(1, "code", pa.array(np.array(other, dtype=returns)))
    risks = risks.set_column(1, "code", pa.array(np.array(other, dtype=risk)))
    report = api.portfolio_report(
        positions.take([2, 1, 3, 0]),
        outcomes.take([1, 2, 0, 3]),
        risk_table=risks.take([3, 0, 2, 1]),
        turnover_basis="drifted",
    )
    for name in ("positions", "security"):
        assert report[name]["code"].type == positions["code"].type
        assert report[name]["code"].to_pylist() == codes
    np.testing.assert_allclose(report["performance"]["gross_return"], [0.05, 0.03])
    np.testing.assert_allclose(report["exposures"]["BETA"], [1.5, 4.0])


def test_drifted_float16_holding_does_not_round_nearby_return_code_to_match():
    positions = _daily_panel(np.ones(2, dtype=np.float16), weight=[1.0, 1.0])
    returns = _daily_panel([1.0, np.nextafter(1.0, 2.0)])
    with pytest.raises(ValueError, match="Missing return"):
        api.portfolio_report(positions, returns, turnover_basis="drifted")


@pytest.mark.parametrize("name", ["trial_id", "path_id", "code"])
def test_drifted_float16_keys_reject_nan_null_and_signed_zero_duplicates(name):
    panel = _daily_panel(
        [1, 1],
        trade_date=[day(5)] * 2,
        label_end_date=[day(6)] * 2,
        trial_id=[1, 1],
        path_id=[1, 1],
    )
    for value, message in [(np.nan, "NaN"), (None, "null"), (-0.0, "duplicate")]:
        keys = pa.array(
            [np.float16(0), None if value is None else np.float16(value)], type=pa.float16()
        )
        rows = panel.set_column(panel.schema.get_field_index(name), name, keys)
        with pytest.raises(ValueError, match=f"{message}.*{name}"):
            api.replay_predictions(rows, top_n=1, turnover_basis="drifted")


@pytest.mark.parametrize("entry", ["portfolio", "replay"])
def test_drifted_independent_int8_dictionaries_across_batches(entry):
    width = 65
    chunks = []
    expected = []
    for i in range(2):
        names = [f"{i}-{j:03d}" for j in range(width)]
        expected.extend(names)
        codes = pa.DictionaryArray.from_arrays(pa.array(range(width), type=pa.int8()), names)
        chunks.append(
            pa.table(
                {
                    "code": codes,
                    "trade_date": [day(5 + i)] * width,
                    "label_end_date": [day(6 + i)] * width,
                    "weight": [1.0 / width] * width,
                    "dx": [0.0] * width,
                    "prediction": [1.0] * width,
                }
            )
        )
    panel = pa.concat_tables(chunks)
    options = dict(turnover_basis="drifted", transaction_cost_bps=10)
    if entry == "portfolio":
        result = api.portfolio_report(panel.to_reader(), **options)
    else:
        result = api.replay_predictions(panel.drop(["weight"]).to_reader(), top_n=width, **options)
    result["positions"].validate(full=True)
    assert result["positions"]["code"].type == panel["code"].type
    assert result["positions"]["code"].to_pylist() == expected
    np.testing.assert_allclose(result["performance"]["nav"], [0.999, 0.997001], rtol=0, atol=1e-12)


@pytest.mark.parametrize("field", ["path_id", "trial_id", "code"])
def test_drifted_empty_decoded_large_string_is_invalid(field):
    empty = pa.array(["", ""], type=pa.large_string()).dictionary_encode()
    with pytest.raises(ValueError, match=field):
        if field == "code":
            api.portfolio_report(_daily_panel(empty, weight=[1.0, 1.0]), turnover_basis="drifted")
        else:
            panel = _daily_panel(["A", "A"], **{field: empty})
            api.replay_predictions(panel, top_n=1, turnover_basis="drifted")


def test_drifted_large_string_dictionary_can_match_plain_utf8_returns():
    codes = pa.array(["A", "A"], type=pa.large_string()).dictionary_encode()
    positions = _daily_panel(codes, weight=[1.0, 1.0]).select(["trade_date", "code", "weight"])
    report = api.portfolio_report(
        positions, _daily_panel(["A", "A"]), turnover_basis="drifted", transaction_cost_bps=10
    )
    assert report["positions"]["code"].type == codes.type
    np.testing.assert_allclose(report["performance"]["nav"], [0.999, 0.998999], rtol=0, atol=1e-12)

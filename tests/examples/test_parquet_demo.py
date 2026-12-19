import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pytest

from alphamind.data.arrow import read_parquet

DEMO = Path(__file__).parents[2] / "examples" / "parquet_demo" / "demo.py"


def test_parquet_demo_runs_end_to_end(tmp_path):
    result = subprocess.run(
        [sys.executable, str(DEMO), "--output", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Created 20 Parquet artifacts" in result.stdout
    manifest = read_parquet(tmp_path / "manifest.parquet")
    assert manifest.num_rows == 20
    assert "features/processed.parquet" in manifest["artifact"].to_pylist()

    research = read_parquet(tmp_path / "input/research.parquet")
    processed = read_parquet(tmp_path / "features/processed.parquet")
    assert research.num_rows == 254 * 3000
    close = research["close"].to_numpy().reshape(254, 3000)
    forward_log_returns = research["dx"].to_numpy().reshape(254, 3000)
    np.testing.assert_allclose(
        forward_log_returns[:-1], np.log(close[1:] / close[:-1]), rtol=0, atol=1e-14
    )
    next_session_return = np.random.default_rng(20261124).normal(0.001, 0.015, size=3000)
    np.testing.assert_allclose(
        forward_log_returns[-1],
        np.log1p(next_session_return),
        rtol=0,
        atol=1e-14,
        err_msg="The final label must use the separate next-session draw.",
    )
    assert processed.num_rows == 252 * 3000
    assert processed.column_names == ["trade_date", "code", "dx", "momentum", "value"]

    optimized = read_parquet(tmp_path / "portfolio/optimized.parquet")
    assert optimized.num_rows == 3000
    assert pc.sum(optimized["weight"]).as_py() == pytest.approx(1.0)

    backtest = read_parquet(tmp_path / "backtest/returns.parquet")
    assert backtest.num_rows == 252
    assert pc.sum(backtest["leverage"]).as_py() == pytest.approx(252.0)
    turnover = read_parquet(tmp_path / "backtest/turnover.parquet")
    np.testing.assert_allclose(turnover["weight"].to_pylist(), backtest["turn_over"].to_pylist())

    positions = read_parquet(tmp_path / "backtest/positions.parquet")
    assert positions.num_rows == 252 * 3000
    last_date = backtest["trade_date"][-1]
    last_positions = positions.filter(pc.equal(positions["trade_date"], last_date)).sort_by("code")
    last_research = research.slice(research.num_rows - 3000)
    assert last_research["trade_date"][0] == last_date
    assert last_positions["code"].equals(last_research["code"])
    expected_return = np.log1p(last_positions["weight"].to_numpy() @ next_session_return)
    assert backtest["return"][-1].as_py() == pytest.approx(expected_return, abs=1e-14)
    selected = positions.filter(pc.greater(positions["weight"], 0.0))
    counts = selected.group_by("trade_date").aggregate([("weight", "count")])
    assert counts.num_rows == 252
    assert counts["weight_count"].to_pylist() == [500] * 252

    attribution = read_parquet(tmp_path / "analysis/return_attribution.parquet")
    assert attribution.column_names == ["trade_date", "idiosyncratic", "BETA", "SIZE"]


def test_demo_uses_only_labels_ending_before_prediction(tmp_path):
    import datetime as dt
    import runpy

    import pyarrow as pa

    from alphamind.data.arrow import write_parquet

    predict = runpy.run_path(str(DEMO))["train_and_predict"]
    panel = pa.table(
        {
            "trade_date": [dt.date(2026, 1, d) for d in [5, 6, 7, 8] for _ in range(3)],
            "code": ["A", "B", "C"] * 4,
            "momentum": [1.0, 2.0, 3.0] * 4,
            "value": [2.0, 0.0, 1.0] * 4,
            "dx": [1.0, 2.0, 3.0] * 2 + [101.0, 102.0, 103.0] * 2,
        }
    )
    write_parquet(panel, tmp_path / "features" / "processed.parquet")
    predictions = predict(tmp_path)
    assert predictions.column_names == ["code", "prediction", "trade_date"]
    np.testing.assert_allclose(predictions["prediction"].to_numpy(), [1.0, 2.0, 3.0])


def test_demo_compounds_security_returns_before_weighting(tmp_path):
    import datetime as dt
    import runpy

    import pyarrow as pa

    from alphamind.data.arrow import write_parquet

    backtest = runpy.run_path(str(DEMO))["run_file_backtest"]
    backtest.__globals__["N_SELECTED"] = 2
    panel = pa.table(
        {
            "trade_date": [dt.date(2026, 1, 5)] * 2,
            "code": ["A", "B"],
            "momentum": [1.0, 2.0],
            "value": [1.0, 1.0],
            "dx": np.log1p([0.2, -0.1]),
        }
    )
    write_parquet(panel, tmp_path / "features" / "processed.parquet")
    backtest(tmp_path)
    result = read_parquet(tmp_path / "backtest" / "returns.parquet")
    assert np.expm1(result["return"][0].as_py()) == pytest.approx(0.05)


def test_demo_repeats_holdings_at_current_date_and_matches_keys(tmp_path):
    import datetime as dt
    import runpy

    import pyarrow as pa

    from alphamind.data.arrow import write_parquet

    demo = runpy.run_path(str(DEMO))
    run = demo["run_file_backtest"]
    run.__globals__["N_SELECTED"] = 1
    days = [dt.date(2026, 1, i) for i in [5, 5, 6, 6]]
    table = pa.table(
        {
            "trade_date": days,
            "code": [1, 2, 2, 1],
            "momentum": [2.0, 1.0, 1.0, 2.0],
            "value": [2.0, 1.0, 1.0, 2.0],
            "dx": np.log1p([0.05, 0.10, 0.10, 0.02]),
        }
    )
    write_parquet(table, tmp_path / "features/processed.parquet")
    pos = run(tmp_path)
    assert [d.day for d in pos["trade_date"].to_pylist()] == [5, 5, 6, 6]
    perf = read_parquet(tmp_path / "backtest/returns.parquet")
    np.testing.assert_allclose(np.expm1(perf["return"].to_numpy()), [0.05, 0.02])
    assert perf["turn_over"].to_pylist() == [1.0, 0.0]


def test_research_demo_separates_search_and_holdout_and_balances_books(tmp_path):
    root = tmp_path / "study"
    subprocess.run(
        [sys.executable, str(DEMO.with_name("research.py")), "--output", str(root)], check=True
    )

    def load(name):
        return read_parquet(root / (name + ".parquet"))

    dev = load("development/linear/predictions")
    hold = load("holdout/linear/predictions")
    assert pc.max(dev["label_end_date"]).as_py() < pc.min(hold["trade_date"]).as_py()
    assert load("holdout/linear/folds").num_rows == 1
    assert set(load("development/rank-summary")["strategy"].to_pylist()) == {
        "baseline",
        "linear",
        "fixed",
        "forest",
        "noise",
    }
    assert load("development/linear/paired")["coverage"].to_pylist() == [1.0] * 24
    assert load("development/selection")["pbo"][0].as_py() in np.arange(7) / 6
    perf = load("development/linear/constrained/performance")
    attr = load("development/linear/constrained/attribution")
    np.testing.assert_allclose(
        sum(attr[name].to_numpy() for name in attr.column_names if name != "trade_date"),
        perf["net_return"],
        atol=1e-12,
    )
    for group in ("Auto", "Health", "Bank"):
        np.testing.assert_allclose(
            load("development/linear/constrained/exposures")[group], 1 / 3, atol=1e-6
        )
    stress = load("development/stress")
    assert set(stress["scenario"].to_pylist()) == {"base", "double_cost", "delay", "exclude_auto"}
    assert load("development/cpcv/performance").num_rows == 56 * 5
    assert load("development/meta/metrics")["brier"].null_count == 0
    assert load("development/importance").num_rows == 6
    assert load("development/trials").num_rows == 7
    assert load("holdout/trials").num_rows == 5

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
    expected_return = last_positions["weight"].to_numpy() @ np.log1p(next_session_return)
    assert backtest["return"][-1].as_py() == pytest.approx(expected_return, abs=1e-14)
    selected = positions.filter(pc.greater(positions["weight"], 0.0))
    counts = selected.group_by("trade_date").aggregate([("weight", "count")])
    assert counts.num_rows == 252
    assert counts["weight_count"].to_pylist() == [500] * 252

    attribution = read_parquet(tmp_path / "analysis/return_attribution.parquet")
    assert attribution.column_names == ["trade_date", "idiosyncratic", "BETA", "SIZE"]

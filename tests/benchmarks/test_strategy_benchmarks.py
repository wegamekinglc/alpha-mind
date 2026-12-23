"""Check the two separately timed phases of the synthetic strategy."""

import numpy as np
import pytest

from alphamind.benchmarks.runner import WORKLOADS
from alphamind.strategy.strategy import Strategy


@pytest.mark.parametrize("size", [1, 199])
def test_strategy_benchmarks_separate_preparation_and_replay(size, monkeypatch):
    prepared = []
    original = Strategy.prepare_backtest_data

    def prepare(strategy):
        original(strategy)
        prepared.append(strategy.total_data)

    monkeypatch.setattr(Strategy, "prepare_backtest_data", prepare)
    build = WORKLOADS["strategy_prepare"](size)
    assert not prepared
    rows = build()
    assert rows.equals(build()) and len(prepared) == 2
    assert len(rows) == size
    assert (rows["label_end_date"].to_numpy() > rows["trade_date"].to_numpy()).all()

    replay = WORKLOADS["strategy_run"](size)
    assert len(prepared) == 3 and rows.equals(prepared[-1])
    performance, holdings = replay()
    again = replay()
    assert len(prepared) == 3
    assert performance.equals(again[0]) and holdings.equals(again[1])
    assert holdings.select(["trade_date", "code", "dx"]).equals(
        rows.select(["trade_date", "code", "dx"])
    )
    dates, day = np.unique(rows["trade_date"].to_numpy(), return_inverse=True)
    assert len(performance) == len(dates) + 1
    scores = rows["x"].to_numpy()
    expected = scores / np.bincount(day, scores)[day]
    np.testing.assert_allclose(holdings["weight"], expected)
    np.testing.assert_allclose(performance["leverage"], np.r_[0.0, np.ones(len(dates))])
    returns = np.bincount(day, expected * np.expm1(rows["dx"].to_numpy()))
    np.testing.assert_allclose(performance["returns"], np.r_[0.0, np.log1p(returns)])
    # The final partial day exits the second name.
    if size == 199:
        np.testing.assert_allclose(performance["turn_over"], [0.0, 1.0] + [2 / 3] * 98 + [4 / 3])

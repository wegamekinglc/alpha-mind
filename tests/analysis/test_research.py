import datetime as dt

import numpy as np
import pyarrow as pa
import pytest
from scipy.stats import norm

import alphamind.api as api
from alphamind.analysis.experiments import _permutation


def date(i):
    return dt.date(2026, 1, i)


def candidates():
    a = np.array([0.01, 0.02, -0.01, 0.02, -0.01, -0.02, 0.01, -0.02])

    def report(x):
        return pa.table(
            {
                "trade_date": [date(i) for i in range(1, 9)],
                "period_end": [date(i) for i in range(2, 10)],
                "net_return": x,
            }
        )

    return {"long": report(a), "short": report(-a)}


def test_single_frequency_sharpe_and_search_penalty():
    x = np.array([-0.01, 0.03, 0.01, 0.03, -0.01, 0.01])
    sr = x.mean() / x.std(ddof=1)
    assert api.probabilistic_sharpe_ratio(x, benchmark=sr) == pytest.approx(0.5)
    assert api.probabilistic_sharpe_ratio(x) == pytest.approx(
        norm.cdf(sr * np.sqrt(5 / (1 + 0.5 * sr**2 / 4)))
    )
    assert api.deflated_sharpe_ratio(
        x, [0.0, 0.1, 0.2], effective_trials=3
    ) < api.probabilistic_sharpe_ratio(x)
    with pytest.raises(ValueError, match="effective_trials"):
        api.deflated_sharpe_ratio(x, [0.0, 0.1], effective_trials=3)
    for bad in ([0.01] * 6, [0.01, None, 0.02, 0.03], [0.01, 0.02]):
        with pytest.raises(ValueError):
            api.probabilistic_sharpe_ratio(bad)


def test_pbo_uses_complements_and_common_calendar():
    inputs = candidates()
    inputs["short"] = inputs["short"].take(np.arange(7, -1, -1))
    result = api.probability_of_backtest_overfitting(inputs, n_blocks=2)
    assert result["pbo"] == 1.0
    assert result["splits"]["winner"].to_pylist() == ["long", "short"]
    np.testing.assert_allclose(result["splits"]["logit"], -np.log(2))
    assert api.probability_of_backtest_overfitting(inputs, n_blocks=4)["splits"].num_rows == 6
    summary = api.compare_returns(inputs)
    assert summary["dsr"].null_count == 2
    assert summary["max_drawdown"][1].as_py() >= 0.01
    assert api.compare_returns(inputs, effective_trials=2)["psr"].to_pylist() == pytest.approx(
        [0.5, 0.5]
    )
    with pytest.raises(ValueError, match="even"):
        api.probability_of_backtest_overfitting(inputs, n_blocks=3)
    with pytest.raises(ValueError, match="period"):
        api.compare_returns({**inputs, "bad": inputs["short"].slice(1)})


def test_paired_ic_uses_common_finite_rows_and_checks_labels():
    a = pa.table(
        {
            "trade_date": [date(1)] * 4 + [date(2)] * 4,
            "code": [1, 2, 3, 4] * 2,
            "target": [1.0, 2.0, 3.0, 4.0] * 2,
            "prediction": [4.0, 3.0, 2.0, 1.0] * 2,
        }
    )
    b = a.set_column(3, "prediction", pa.array([1.0, 2.0, 3.0, None] * 2)).take(
        np.arange(7, -1, -1)
    )
    result = api.compare_predictions(a, b)
    np.testing.assert_allclose(result["rank_ic_delta"], 2.0)
    np.testing.assert_allclose(result["coverage"], 0.75)
    with pytest.raises(ValueError, match="target"):
        api.compare_predictions(a, b.set_column(2, "target", pa.array(np.ones(8))))
    with pytest.raises(ValueError, match="keys"):
        api.compare_predictions(a, b.slice(1))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize(
    "strata, groups",
    [
        ((), [[0, 2, 3, 6, 9, 10, 11], [1, 4, 7], [5, 8]]),
        (("sector", "signal_at"), [[0, 2, 10, 11], [1, 4, 7], [3, 6], [5, 8], [9]]),
    ],
)
def test_permutation_preserves_first_seen_groups_and_random_stream(unit, strata, groups):
    dates = [2, 1, 2, 2, 1, None, 2, 1, None, 2, 2, 2]
    times = [1, 1, 1, 2, 1, 0, 2, 1, 0, 1, 1, 1]
    test = pa.table(
        {
            "trade_date": pa.array(dates, type=pa.timestamp(unit, tz="UTC")),
            "sector": ["X", None, "X", "X", None, "A", "X", None, "A", None, "X", "X"],
            "signal_at": pa.array(times, type=pa.timestamp(unit, tz="Asia/Shanghai")),
        }
    )
    test = pa.concat_tables([test.slice(0, 5), test.slice(5)])
    rng = np.random.default_rng(42)
    reference = np.random.default_rng(42)
    for _ in range(3):
        expected = np.empty(len(test), dtype=np.int64)
        for group in groups:
            expected[group] = reference.permutation(group)
        np.testing.assert_array_equal(_permutation(test, strata, rng), expected)
    assert rng.random() == reference.random()


def test_grouped_holdout_importance_recovers_signal_and_repeated_copy():
    x = np.tile(np.arange(8, dtype=float), 10)
    raw = pa.table(
        {
            "trade_date": [date(i) for i in range(1, 11) for _ in range(8)],
            "code": x.astype(int),
            "label_end_date": [date(i) for i in range(2, 12) for _ in range(8)],
            "signal": x,
            "copy": x,
            "noise": np.random.default_rng(1).normal(size=80),
            "industry": x.astype(int) % 2,
            "dx": 0.1 * x,
        }
    )
    model = api.LinearRegression(features=["signal", "copy", "noise"])
    options = dict(
        groups={"pair": ["signal", "copy"], "noise": ["noise"]},
        min_train_dates=6,
        test_dates=2,
        seed=12,
        strata=["industry"],
    )
    rows = api.out_of_sample_importance(raw, model, **options)
    assert rows.equals(api.out_of_sample_importance(raw, model, **options))
    assert rows.num_rows == 4
    repeated = api.out_of_sample_importance(raw, model, repeats=4, **options)
    assert repeated["repeats"].to_pylist() == [4] * 4
    assert max(repeated["permutation_std"].to_pylist()) > 0.0
    for row in rows.to_pylist():
        if row["group"] == "pair":
            assert row["permutation_increase"] > 0 and row["drop_increase"] > 0
            assert row["single_mse"] == pytest.approx(0)
        else:
            assert row["permutation_increase"] == pytest.approx(0)
            assert row["drop_increase"] == pytest.approx(0)
            assert row["single_mse"] > 0
    assert set(model.features) == {"signal", "noise", "copy"}
    with pytest.raises(ValueError, match="group"):
        api.out_of_sample_importance(raw, model, min_train_dates=5, seed=1, groups={"bad": ["dx"]})


def test_hrp_and_allocators_are_forward_only_and_order_independent():
    inputs = candidates()
    short = inputs["short"]
    inputs["short"] = short.set_column(
        2, "net_return", pa.array([-0.02, 0.04, -0.02, 0.04, -0.02, -0.04, 0.02, -0.04])
    )
    static = api.hierarchical_risk_parity(inputs)
    assert static.equals(api.hierarchical_risk_parity(dict(reversed(list(inputs.items())))))
    a, b = [t["net_return"].to_numpy().var() for t in inputs.values()]
    np.testing.assert_allclose(static["weight"], [b / (a + b), a / (a + b)])
    result = api.rolling_allocations(inputs, lookback=4, transaction_cost_bps=10)
    assert result["performance"].num_rows == 12
    assert result["performance"]["trade_date"][0].as_py().day == 6
    assert (
        api.rolling_allocations(inputs, lookback=4, include_same_day=True)["performance"].num_rows
        == 16
    )
    assert set(result["performance"]["method"].to_pylist()) == {
        "equal",
        "inverse_variance",
        "hrp",
        "minimum_variance",
    }
    pos = result["positions"]
    for i in range(0, pos.num_rows, 2):
        assert sum(pos["weight"].slice(i, 2).to_pylist()) == pytest.approx(1.0)
        assert sum(pos["risk_share"].slice(i, 2).to_pylist()) == pytest.approx(1.0)
    updated = short.set_column(
        2, "net_return", pa.array(inputs["short"]["net_return"].to_pylist()[:-1] + [0.8])
    )
    other = api.rolling_allocations({**inputs, "short": updated}, lookback=4)
    assert other["positions"].equals(pos)
    with pytest.raises(ValueError, match="variance"):
        api.hierarchical_risk_parity(
            {**inputs, "bad": short.set_column(2, "net_return", pa.array([0.0] * 8))}
        )


def test_daily_block_uncertainty_is_reproducible_and_requires_contiguous_observations():
    data = pa.table(
        {"trade_date": [date(i) for i in range(1, 7)], "delta": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]}
    )
    args = dict(column="delta", block_size=3, seed=1, draws=500, confidence=0.99)
    stats = api.block_mean_interval(data, **args)
    assert stats.equals(api.block_mean_interval(data.take(np.arange(5, -1, -1)), **args))
    assert stats["lower"][0].as_py() == -1.0 and stats["upper"][0].as_py() == 1.0
    assert stats["mean"][0].as_py() == 0.0
    with pytest.raises(ValueError, match="finite"):
        api.block_mean_interval(
            data.set_column(1, "delta", pa.array([None, 0.0, 0.0, 1.0, 1.0, 1.0])), **args
        )


def test_compare_returns_consumes_each_arrow_reader_once():
    reports = {
        name: t.append_column("turn_over", pa.array([0.5] * 8)).append_column(
            "transaction_cost", pa.array([0.001] * 8)
        )
        for name, t in candidates().items()
    }
    readers = {
        name: pa.RecordBatchReader.from_batches(t.schema, t.to_batches(max_chunksize=2))
        for name, t in reports.items()
    }
    assert api.compare_returns(readers).equals(api.compare_returns(reports))

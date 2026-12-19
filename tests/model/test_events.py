import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

import alphamind.api as api


def day(i):
    return dt.date(2026, 1, i)


def test_barriers_stop_at_first_touch_and_distinguish_unresolved_paths():
    prices = pa.table(
        {
            "trade_date": [day(i) for i in range(1, 6)],
            "code": ["A"] * 5,
            "close": [100.0, 111.0, 100.0, 101.0, 102.0],
        }
    )
    events = prices.select(["trade_date", "code"]).append_column("side", pa.array([1, -1, 1, 1, 1]))
    labels = api.triple_barrier_labels(
        prices.take([4, 3, 2, 1, 0]),
        events,
        horizon=2,
        take_profit=0.08,
        stop_loss=0.08,
        transaction_cost_bps=50,
    )
    assert labels["touch"].to_pylist() == ["profit", "profit", "vertical", "censored", "censored"]
    assert labels["target"].to_pylist() == [1, 1, 1, None, None]
    assert labels["label_end_date"][0].as_py().day == 2
    np.testing.assert_allclose(labels["net_return"][:3], [0.105, 11 / 111 - 0.005, 0.015])
    assert api.sample_index(labels).num_rows == 5
    raw = api.triple_barrier_labels(
        prices, events.drop(["side"]), horizon=1, take_profit=0.02, stop_loss=0.02
    )
    assert raw["target"].to_pylist() == [1, -1, 1, 1, None]
    assert raw["touch"][1].as_py() == "stop"
    with pytest.raises(ValueError, match="side"):
        api.triple_barrier_labels(
            prices,
            events.set_column(2, "side", pa.array([0] * 5)),
            horizon=1,
            take_profit=0.1,
            stop_loss=0.1,
        )


def test_ohlc_open_gap_and_unknown_order_are_explicit():
    prices = pa.table(
        {
            "trade_date": [day(i) for i in range(1, 5)],
            "code": [1] * 4,
            "open": [100.0, 100.0, 85.0, 100.0],
            "high": [100.0, 115.0, 107.0, 110.0],
            "low": [100.0, 89.0, 80.0, 99.0],
            "close": [100.0] * 4,
        }
    )
    events = (
        prices.select(["trade_date", "code"])
        .slice(0, 3)
        .append_column("volatility", pa.array([0.1, 0.1, 0.05]))
    )
    out = api.triple_barrier_labels(
        prices, events, horizon=1, take_profit=1.0, stop_loss=1.0, mode="ohlc"
    )
    assert out["touch"].to_pylist() == ["ambiguous", "stop", "profit"]
    assert out["exit_price"].to_pylist() == [None, 85.0, 105.0]
    assert out["target"].to_pylist() == [None, -1, 1]
    assert out["dx"][0].as_py() is None
    with pytest.raises(ValueError, match="OHLC"):
        api.triple_barrier_labels(
            prices.drop(["open"]), events, horizon=1, take_profit=1.0, stop_loss=1.0, mode="ohlc"
        )


def binary_panel():
    x = np.tile(np.array([-2.0, -1.0, 1.0, 2.0]), 14)
    return pa.table(
        {
            "trade_date": [day(i) for i in range(1, 15) for _ in range(4)],
            "label_end_date": [day(i + 1) for i in range(1, 15) for _ in range(4)],
            "label_start": [day(i + 1) for i in range(1, 15) for _ in range(4)],
            "code": list("ABCD") * 14,
            "x": x,
            "dx": np.tile([-0.02, 0.005, 0.001, 0.03], 14),
            "up": (x > 0).astype(int),
        }
    )


def test_meta_labels_require_forward_provenance_and_deduct_cost_once():
    raw = binary_panel()
    model = api.ConstLinearModel(features=["x"], weights={"x": 1.0})
    result = api.run_walk_forward(raw, model, trial_id="primary", min_train_dates=4)
    meta = api.meta_labels(result, transaction_cost_bps=20)
    assert meta["side"].to_pylist() == [-1, -1, 1, 1] * 10
    assert meta["target"].to_pylist() == [1, 0, 0, 1] * 10
    assert meta["primary_score"].to_pylist() == [-2.0, -1.0, 1.0, 2.0] * 10
    with pytest.raises(ValueError, match="walk_forward"):
        api.meta_labels(api.run_cpcv(raw, model, trial_id="not-forward", n_groups=3))
    result["predictions"] = result["predictions"].set_column(
        0, "trade_date", pa.array([day(1)] * 40)
    )
    with pytest.raises(ValueError, match="fold"):
        api.meta_labels(result)


def test_calibration_is_later_than_fit_and_earlier_than_test():
    panel = binary_panel()
    model = api.LogisticRegression(features=["x"])

    def calibrated(raw):
        return api.run_walk_forward(
            raw,
            model,
            trial_id="accept",
            min_train_dates=11,
            test_dates=3,
            target="up",
            positive_class=1,
            calibration_dates=3,
        )

    result = calibrated(panel)
    fold = result["folds"].to_pylist()[0]
    assert fold["train_rows"] == 24
    assert fold["latest_label_available_at"] < fold["calibration_start"] < fold["test_start"]
    assert fold["calibration_rows"] == 12
    metrics = result["metrics"]
    assert max(metrics["brier"].to_pylist()) < 0.25
    assert max(metrics["log_loss"].to_pylist()) < np.log(2.0)
    actual = result["predictions"]["prediction"]
    changed = panel.set_column(6, "up", pa.array(panel["up"].to_pylist()[:-12] + [0] * 12))
    assert calibrated(changed)["predictions"]["prediction"].equals(actual)
    with pytest.raises(ValueError, match="positive_class"):
        api.run_walk_forward(
            panel, model, trial_id="bad", min_train_dates=10, target="up", positive_class=2
        )


@pytest.mark.parametrize(
    "model",
    [api.LogisticRegression(features=["x"]), api.XGBTrainer(features=["x"], n_estimators=3)],
)
def test_predict_probability_respects_class_mapping(model):
    panel = binary_panel()
    model.fit(panel, panel["up"].to_numpy())
    one = model.predict_probability(panel, positive_class=1)
    zero = model.predict_probability(panel, positive_class=0)
    np.testing.assert_allclose(one + zero, 1.0)
    assert one[-1] > one[0]


def test_exact_touch_and_next_security_does_not_extend_horizon():
    prices = pa.table(
        {
            "trade_date": [day(1), day(2), day(1)],
            "code": ["A", "A", "B"],
            "close": [100.0, 110.0, 300.0],
        }
    )
    labels = api.triple_barrier_labels(
        prices, prices.select(["code", "trade_date"]), horizon=2, take_profit=0.1, stop_loss=0.05
    )
    assert labels["touch"].to_pylist() == ["profit", "censored", "censored"]


@pytest.mark.parametrize("where", ["calibration", "test"])
def test_binary_probability_never_turns_an_unexpected_class_into_a_negative(where):
    raw = binary_panel()
    labels = raw["up"].to_pylist()
    labels[32 if where == "calibration" else -1] = 2
    raw = raw.set_column(6, "up", pa.array(labels))
    with pytest.raises(ValueError, match="class"):
        api.run_walk_forward(
            raw,
            api.LogisticRegression(features=["x"]),
            trial_id="binary",
            min_train_dates=11,
            test_dates=3,
            target="up",
            positive_class=1,
            calibration_dates=3,
        )


def test_short_barriers_use_executable_gap_and_reverse_high_low():
    prices = pa.table(
        {
            "trade_date": [day(1), day(2), day(3)],
            "code": [3] * 3,
            "close": [100.0] * 3,
            "open": [100.0, 112.0, 100.0],
            "high": [100.0, 118.0, 101.0],
            "low": [100.0, 80.0, 88.0],
        }
    )
    events = (
        prices.select(["trade_date", "code"]).slice(0, 2).append_column("side", pa.array([-1, -1]))
    )
    labels = api.triple_barrier_labels(
        prices, events, horizon=1, take_profit=0.1, stop_loss=0.05, mode="ohlc"
    )
    assert labels["exit_price"].to_pylist() == [112.0, 90.0]
    assert labels["touch"].to_pylist() == ["stop", "profit"]
    assert labels["target"].to_pylist() == [0, 1]
    np.testing.assert_allclose(labels["net_return"], [-0.12, 0.1])

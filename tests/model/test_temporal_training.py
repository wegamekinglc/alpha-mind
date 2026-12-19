import datetime as dt

import numpy as np
import pyarrow as pa
import pytest
import xgboost as xgb

from alphamind.api import LinearRegression, XGBTrainer, load_model, train_model


def panel():
    days = [dt.date(2026, 1, i) for i in range(1, 11) for _ in range(6)]
    x = np.tile(np.arange(6, dtype=float), 10)
    return pa.table(
        {
            "x": x,
            "trade_date": days,
            "label_end_date": [d + dt.timedelta(days=1) for d in days],
            "code": list("ABCDEF") * 10,
        }
    ), x


def test_trailing_dates_and_maturity_before_early_stopping(monkeypatch):
    x, y = panel()
    permutation = np.random.default_rng(123).permutation(len(y))
    captured = {}

    def train(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(xgb, "train", train)
    model = XGBTrainer(features=["x"], eval_sample=0.2, early_stopping_rounds=3)
    labels = np.repeat(np.arange(1, 11), 6).astype(float)
    model.fit(x.take(permutation), labels[permutation])
    np.testing.assert_array_equal(np.sort(captured["dtrain"].get_label()), labels[:42])
    np.testing.assert_array_equal(np.sort(captured["evals"][0][0].get_label()), labels[48:])
    assert model.validation_start.day == 9
    assert model.validation_end.day == 10


def test_explicit_validation_predicts_with_best_rounds_and_persists():
    x, y = panel()
    model = XGBTrainer(
        features=["x"],
        objective="reg:squarederror",
        n_estimators=16,
        early_stopping_rounds=2,
        learning_rate=0.5,
    )
    fitted, _, _ = train_model(
        "2026-01-12",
        model,
        x_values=x.slice(0, 36),
        y_values=y[:36],
        eval_set=(x.slice(42), -y[42:]),
        sample_weight=np.ones(36),
    )
    assert fitted.impl.num_boosted_rounds() > fitted.prediction_rounds == 1
    expected = fitted.impl.predict(xgb.DMatrix(y[:, None]), iteration_range=(0, 1))
    for estimator in (fitted, load_model(fitted.save())):
        np.testing.assert_allclose(estimator.predict(x), expected)
        assert estimator.ic(x, y[:, None]) == pytest.approx(np.corrcoef(expected, y)[0, 1])
        assert estimator.score(x, y) == pytest.approx(
            1 - np.sum((y - expected) ** 2) / np.sum((y - y.mean()) ** 2)
        )
    assert model.impl is None


def test_sparse_importance_aligns_f10_and_zero_use_features():
    features = [f"x{i:02}" for i in range(12)]
    y = np.repeat([0.0, 1.0], 30)
    x = pa.table({name: y if i == 10 else np.ones(60) for i, name in enumerate(features)})
    model = XGBTrainer(features=features, n_estimators=4)
    model.fit(x, y)
    assert list(model.importances) == [0.0] * 10 + [4.0, 0.0]
    table = model.feature_importance()
    assert table.column_names == ["feature", "method", "value"]
    assert table["feature"].to_pylist() == model.features
    assert table["value"].to_pylist() == model.importances
    assert model.feature_importance("gain")["value"][10].as_py() > 0
    assert model.score(x, y) == 1.0
    assert model.ic(x, y) == pytest.approx(1.0)


def test_native_ic_uses_predictions_and_validates_single_output():
    x, y = panel()
    model = XGBTrainer(features=["x"], objective="reg:squarederror", n_estimators=2)
    model.fit(x, y)
    assert model.ic(x, y[:, None]) > 0.95
    assert np.isnan(model.ic(x, np.ones_like(y)))
    for bad in [y[:-1], np.column_stack([y, y])]:
        with pytest.raises(ValueError, match="shape|length"):
            model.ic(x, bad)


def test_explicit_validation_rejects_overlap_and_conflicting_options():
    x, y = panel()
    for count in [42, 48]:
        with pytest.raises(ValueError, match="validation"):
            XGBTrainer(features=["x"]).fit(
                x.slice(0, count), y[:count], eval_set=(x.slice(42), y[42:])
            )
    with pytest.raises(ValueError, match="eval_sample"):
        XGBTrainer(features=["x"], eval_sample=0.1).fit(x, y, eval_set=(x, y))
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        XGBTrainer(features=["x"], early_stopping_rounds=3).fit(x, y)


def test_weighted_training_is_optional_and_validated():
    x = pa.table({"x": [1.0, 1.0, 1.0]})
    y = np.array([1.0, 3.0, 99.0])
    model = LinearRegression(features=["x"])
    model.fit(x, y, sample_weight=[1.0, 1.0, 0.0])
    np.testing.assert_allclose(model.predict(x), 2.0)
    for w in ([0, 0, 0], [1, -1, 1], [np.nan, 0, 1], [1], [[1, 2, 3]]):
        with pytest.raises(ValueError, match="sample_weight"):
            model.fit(x, y, sample_weight=w)


def test_native_validation_weights_and_legacy_model_load():
    x, y = panel()
    model = XGBTrainer(
        features=["x"],
        objective="reg:squarederror",
        eval_sample=2,
        eval_metric="rmse",
        n_estimators=4,
        early_stopping_rounds=2,
    )
    model.fit(x, y, sample_weight=np.ones(len(y)))
    assert model.params["eval_metric"] == "rmse"
    old = model.save()
    del old["trainer"]
    restored = load_model(old)
    assert restored.params["objective"] == "reg:squarederror"
    assert restored.prediction_rounds == model.impl.num_boosted_rounds()
    with pytest.raises(ValueError, match="sample_weight"):
        model.fit(x, y, sample_weight=[1.0] * 48 + [0.0] * 12)

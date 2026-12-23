import datetime as dt

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from alphamind.api import fetch_data_package, fetch_predict_phase, fetch_train_phase
from alphamind.data.arrow import column_values, validate_unique_keys
from alphamind.data.engines.sqlengine.constants import total_risk_factors
from alphamind.data.engines.universe import Universe
from alphamind.model.data_preparing import prepare_data


class ArrowEngine:
    def __init__(self):
        self.dates = [
            dt.datetime(2026, 1, 5, tzinfo=dt.timezone.utc),
            dt.datetime(2026, 1, 6, tzinfo=dt.timezone.utc),
        ]
        self.keys = {
            "trade_date": [self.dates[0], self.dates[0], self.dates[1], self.dates[1]],
            "code": ["000001", "000002", "000001", "000002"],
        }

    def fetch_factor_range(self, universe, factors, dates=None):
        return pa.table(
            {
                **self.keys,
                "x": [1.0, 3.0, 2.0, 4.0],
                "chgPct": [0.0] * 4,
                "secShortName": ["A", "B"] * 2,
            }
        )

    def fetch_dx_return_range(self, universe, dates=None, horizon=0):
        return pa.table({**self.keys, "dx": [0.01, 0.02, 0.03, 0.04]})

    def fetch_industry_range(self, universe, dates=None):
        return pa.table(
            {**self.keys, "industry_code": ["1", "2"] * 2, "industry": ["Bank", "Auto"] * 2}
        )

    def fetch_benchmark_range(self, benchmark, dates=None):
        return pa.table({**self.keys, "weight": [0.5, 0.5] * 2})

    def fetch_risk_model_range(self, universe, dates=None, risk_model="short"):
        data = {**self.keys, **{name: np.zeros(4) for name in total_risk_factors}}
        return pa.table({"Factor": []}), pa.table(data)


def test_prepare_data_exchanges_only_arrow():
    dates, target, factors = prepare_data(
        ArrowEngine(), ["x"], "2026-01-05", "2026-01-06", "1b", Universe("hs300"), 300
    )

    assert dates == ["2026-01-05", "2026-01-06"]
    assert isinstance(target, pa.Table)
    assert isinstance(factors, pa.Table)
    assert target["dx"].to_pylist() == [0.01, 0.02, 0.03, 0.04]
    assert factors["x"].to_pylist() == [1.0, 3.0, 2.0, 4.0]


def test_train_and_predict_phase_return_arrow():
    engine = ArrowEngine()
    train = fetch_train_phase(engine, ["x"], "2026-01-06", "1b", Universe("hs300"))

    assert isinstance(train["train"]["x"], pa.Table)
    assert column_values(train["train"]["x"], "x").tolist() == [1.0, 3.0]

    predict = fetch_predict_phase(engine, ["x"], "2026-01-06", "1b", Universe("hs300"))

    assert isinstance(predict["predict"]["x"], pa.Table)
    assert column_values(predict["predict"]["x"], "x").tolist() == [2.0, 4.0]
    assert predict["predict"]["code"].tolist() == ["000001", "000002"]


def test_train_phase_does_not_materialize_python_timestamps(monkeypatch):
    original_asarray = np.asarray

    def reject_datetime_lists(values, *args, **kwargs):
        if isinstance(values, list) and values and isinstance(values[0], dt.datetime):
            raise AssertionError("training materialized Python timestamps")
        return original_asarray(values, *args, **kwargs)

    monkeypatch.setattr("alphamind.model.data_preparing.np.asarray", reject_datetime_lists)
    result = fetch_train_phase(ArrowEngine(), ["x"], "2026-01-06", "1b", Universe("hs300"))

    assert column_values(result["train"]["x"], "x").tolist() == [1.0, 3.0]
    np.testing.assert_allclose(result["train"]["y"], [[0.01], [0.02]])
    assert result["train"]["code"].tolist() == ["000001", "000002"]


class TimestampUnitEngine(ArrowEngine):
    def __init__(self, unit):
        super().__init__()
        self.unit = unit

    def cast_dates(self, table):
        index = table.schema.get_field_index("trade_date")
        dates = pc.cast(table["trade_date"], pa.timestamp(self.unit, tz="UTC"))
        return table.set_column(index, "trade_date", dates)

    def fetch_factor_range(self, universe, factors, dates=None):
        return self.cast_dates(super().fetch_factor_range(universe, factors, dates))

    def fetch_dx_return_range(self, universe, dates=None, horizon=0):
        return self.cast_dates(super().fetch_dx_return_range(universe, dates, horizon))

    def fetch_risk_model_range(self, universe, dates=None, risk_model="short"):
        metadata, table = super().fetch_risk_model_range(universe, dates, risk_model)
        return metadata, self.cast_dates(table)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_train_phase_normalizes_utc_timestamp_units(unit):
    result = fetch_train_phase(
        TimestampUnitEngine(unit), ["x"], "2026-01-06", "1b", Universe("hs300")
    )

    assert result["train"]["x"].schema == pa.schema([("x", pa.float64())])
    assert column_values(result["train"]["x"], "x").tolist() == [1.0, 3.0]
    np.testing.assert_allclose(result["train"]["y"], [[0.01], [0.02]])
    assert result["train"]["code"].tolist() == ["000001", "000002"]


@pytest.mark.parametrize(
    "unit, zone, fill",
    [
        ("s", "UTC", False),
        ("ms", "Asia/Shanghai", False),
        ("us", "UTC", True),
        ("ns", "America/New_York", False),
    ],
)
def test_prediction_queries_distinct_sorted_dates_in_source_type(unit, zone, fill):
    engine = ArrowEngine()
    dates = pa.array(engine.keys["trade_date"], type=pa.timestamp(unit, tz=zone))
    engine.keys["trade_date"] = dates
    factors = pa.table({**engine.keys, "BETA": [2.0, 3.0, None if fill else 4.0, 4.0]})
    factors = factors.take([3, 0, 2, 1])
    engine.fetch_factor_range = lambda *a, **kw: pa.concat_tables(
        [factors.slice(0, 2), factors.slice(2)]
    )
    risk = pa.table({**engine.keys, "BETA": [0.0, 1.0, 0.0, 1.0]})
    expected = sorted(set(dates.to_pylist()))

    def fetch_risk(universe, dates, risk_model):
        assert dates == expected
        for actual, original in zip(dates, expected):
            assert type(actual) is type(original)
            assert actual.tzinfo == original.tzinfo
        return None, risk.take([1, 3, 2, 0])

    engine.fetch_risk_model_range = fetch_risk
    result = fetch_predict_phase(
        engine,
        ["BETA"],
        "2026-01-06",
        "1b",
        Universe("hs300"),
        fillna=fill,
        neutralized_risk=["BETA"],
    )["predict"]
    assert result["x"].schema == pa.schema([("BETA", pa.float64())])
    order = np.argsort(result["code"])
    np.testing.assert_array_equal(result["code"][order], ["000001", "000002"])
    np.testing.assert_allclose(result["x"]["BETA"].to_numpy()[order], [4.0, 0.0])
    np.testing.assert_allclose(result["y"][order], [0.03, 0.0])


def test_data_package_preserves_datetime_bucket_keys():
    result = fetch_data_package(
        ArrowEngine(),
        ["x"],
        "2026-01-06",
        "2026-01-06",
        "1b",
        Universe("hs300"),
        300,
    )
    expected = {dt.datetime(2026, 1, 6, tzinfo=dt.timezone.utc)}
    for section, names in (("train", ("x", "y", "risk")), ("predict", ("x", "y", "code"))):
        for name in names:
            assert set(result[section][name]) == expected


class ShuffledFactorEngine(ArrowEngine):
    def fetch_factor_range(self, universe, factors, dates=None):
        return super().fetch_factor_range(universe, factors, dates).take([2, 0, 3, 1])

    def fetch_risk_model_range(self, universe, dates=None, risk_model="short"):
        metadata, risks = super().fetch_risk_model_range(universe, dates, risk_model)
        # Only the first security is exposed on Jan 5, only the second on Jan 6.
        beta = pa.array([1.0, 0.0, 0.0, 1.0])
        return metadata, risks.set_column(risks.schema.get_field_index("BETA"), "BETA", beta)


def test_train_phase_aligns_shuffled_exposures():
    train = fetch_train_phase(
        ShuffledFactorEngine(),
        ["x"],
        "2026-01-06",
        "1b",
        Universe("hs300"),
        neutralized_risk=["BETA"],
    )["train"]

    assert train["code"].tolist() == ["000001", "000002"]
    assert train["x"]["x"].to_pylist() == [0.0, 3.0]
    np.testing.assert_allclose(train["y"], [[0.0], [0.02]])


def test_data_package_aligns_shuffled_exposures():
    engine = ShuffledFactorEngine()
    day = engine.dates[1]
    package = fetch_data_package(
        engine,
        ["x"],
        "2026-01-06",
        "2026-01-06",
        "1b",
        Universe("hs300"),
        300,
        neutralized_risk=["BETA"],
    )

    assert package["train"]["risk"][day].tolist() == [[1.0], [0.0]]
    predict = package["predict"]
    assert predict["code"][day].tolist() == ["000001", "000002"]
    assert predict["risk"][day].tolist() == [[0.0], [1.0]]
    assert predict["x"][day]["x"].to_pylist() == [2.0, 0.0]
    np.testing.assert_allclose(predict["y"][day], [[0.03], [0.0]])
    settlement = package["settlement"]
    assert settlement["code"].to_pylist() == ["000001", "000002"]
    assert settlement["BETA"].to_pylist() == [0.0, 1.0]


def test_train_phase_preserves_processing_risk_and_code_alignment(monkeypatch):
    class RiskEngine(ArrowEngine):
        def fetch_risk_model_range(self, universe, dates=None, risk_model="short"):
            data = {
                **self.keys,
                **{name: np.zeros(4) for name in total_risk_factors},
                "BETA": [0.1, 0.2, 10.0, 20.0],
            }
            return None, pa.table(data)

    def add_one(values, groups):
        return values + 1.0

    def double(values, groups):
        return values * 2.0

    risk_values = []

    def add_risk(risk, values, groups):
        risk_values.append(risk.copy())
        return values + risk

    monkeypatch.setattr("alphamind.data.processing.neutralize", add_risk)
    result = fetch_train_phase(
        RiskEngine(),
        ["x"],
        "2026-01-06",
        "1b",
        Universe("hs300"),
        neutralized_risk=["BETA"],
        pre_process=[add_one],
        post_process=[double],
    )["train"]

    assert result["code"].tolist() == ["000001", "000002"]
    np.testing.assert_allclose(result["x"]["x"].to_numpy(), [4.2, 8.4])
    np.testing.assert_allclose(result["y"].ravel(), [2.22, 2.44])
    for risk in risk_values:
        np.testing.assert_allclose(risk, [[0.1], [0.2]])


def test_train_phase_drops_null_rows_without_changing_code_alignment():
    class NullEngine(ArrowEngine):
        def fetch_factor_range(self, universe, factors, dates=None):
            table = super().fetch_factor_range(universe, factors, dates)
            return table.set_column(2, "x", pa.array([1.0, None, 2.0, 4.0]))

        def fetch_dx_return_range(self, universe, dates=None, horizon=0):
            table = super().fetch_dx_return_range(universe, dates, horizon)
            return table.set_column(2, "dx", pa.array([0.01, 0.02, None, 0.04]))

    result = fetch_train_phase(NullEngine(), ["x"], "2026-01-07", "1b", Universe("hs300"), batch=2)[
        "train"
    ]

    assert result["code"].tolist() == ["000001", "000002"]
    assert result["x"]["x"].to_pylist() == [1.0, 4.0]
    np.testing.assert_allclose(result["y"], [[0.01], [0.04]])


def test_legacy_training_aligns_risk_before_neutralization():
    class Shuffled(ArrowEngine):
        def fetch_factor_range(self, *args, **kwargs):
            return super().fetch_factor_range(*args, **kwargs).take([1, 0, 2, 3])

        def fetch_risk_model_range(self, *args, **kwargs):
            _, risk = super().fetch_risk_model_range(*args, **kwargs)
            return None, risk.set_column(
                risk.schema.get_field_index("BETA"), "BETA", pa.array([1.0, 3.0, 2.0, 4.0])
            )

    train = fetch_train_phase(
        Shuffled(), ["x"], "2026-01-06", "1b", Universe("hs300"), neutralized_risk=["BETA"]
    )["train"]
    assert train["code"].tolist() == ["000001", "000002"]
    np.testing.assert_allclose(train["x"]["x"].to_numpy(), 0.0, atol=1e-12)


def test_legacy_training_does_not_drop_only_label_for_missing_risk():
    class Incomplete(ArrowEngine):
        def fetch_risk_model_range(self, *args, **kwargs):
            _, risk = super().fetch_risk_model_range(*args, **kwargs)
            return None, risk.slice(1)

    train = fetch_train_phase(Incomplete(), ["x"], "2026-01-06", "1b", Universe("hs300"))["train"]
    assert train["code"].tolist() == ["000002"]
    assert train["x"]["x"].to_pylist() == [3.0]
    np.testing.assert_allclose(train["y"], [[0.02]])


def test_train_reuses_validated_rows_before_date_holdout(monkeypatch):
    engine = ArrowEngine()
    factors = engine.fetch_factor_range(None, None).take([3, 0, 2, 1])
    labels = engine.fetch_dx_return_range(None).take([1, 2, 0, 3])
    _, risk = engine.fetch_risk_model_range(None)
    engine.fetch_factor_range = lambda *a, **kw: factors
    engine.fetch_dx_return_range = lambda *a, **kw: labels
    engine.fetch_risk_model_range = lambda *a, **kw: (None, risk.take([2, 3, 1]))
    checked = []

    def validate(table, keys, source):
        validate_unique_keys(table, keys, source)
        checked.append(len(table))

    monkeypatch.setattr("alphamind.model.data_preparing.validate_unique_keys", validate)
    result = fetch_train_phase(
        engine, ["x"], "2026-01-07", "1b", Universe("hs300"), batch=2, validation_size=1
    )
    assert result["train"]["code"].tolist() == ["000002"]
    assert result["train"]["x"]["x"].to_pylist() == [3.0]
    np.testing.assert_allclose(result["train"]["y"], [[0.02]])
    valid = result["validation"]
    assert valid["index"]["trade_date"].to_pylist() == [engine.dates[1]] * 2
    assert valid["code"].tolist() == ["000001", "000002"]
    assert valid["x"]["x"].to_pylist() == [2.0, 4.0]
    np.testing.assert_allclose(valid["y"], [[0.03], [0.04]])
    assert sorted(checked) == [3, 4]


@pytest.mark.parametrize("source", ["factor", "label", "risk"])
@pytest.mark.parametrize("package", [False, True])
def test_aligned_training_rejects_duplicate_rows(source, package):
    engine = ArrowEngine()
    factors = engine.fetch_factor_range(None, None)
    labels = engine.fetch_dx_return_range(None)
    _, risks = engine.fetch_risk_model_range(None)

    def rows(table, name):
        return pa.concat_tables([table, table.slice(0, 1)]) if source == name else table

    engine.fetch_factor_range = lambda *a, **kw: rows(factors, "factor")
    engine.fetch_dx_return_range = lambda *a, **kw: rows(labels, "label")
    engine.fetch_risk_model_range = lambda *a, **kw: (None, rows(risks, "risk"))
    with pytest.raises(ValueError, match="duplicate key.*000001"):
        if package:
            fetch_data_package(
                engine, ["x"], "2026-01-06", "2026-01-06", "1b", Universe("hs300"), 300
            )
        else:
            fetch_train_phase(engine, ["x"], "2026-01-06", "1b", Universe("hs300"))


def test_training_aliases_are_distinct_from_neutralization_columns():
    class Aliased(ArrowEngine):
        def fetch_factor_range(self, *args, **kwargs):
            return pa.table({**self.keys, "BETA": [2.0, 3.0] * 2, "BETA__factor": [4.0, 5.0] * 2})

        def fetch_risk_model_range(self, *args, **kwargs):
            _, risk = super().fetch_risk_model_range(*args, **kwargs)
            return None, risk.set_column(
                risk.schema.get_field_index("BETA"), "BETA", pa.array([1.0, 0.0] * 2)
            )

    train = fetch_train_phase(
        Aliased(),
        ["BETA", "BETA__factor"],
        "2026-01-06",
        "1b",
        Universe("hs300"),
        neutralized_risk=["BETA"],
    )["train"]
    assert train["x"].to_pydict() == {"BETA": [0.0, 3.0], "BETA__factor": [0.0, 5.0]}


@pytest.mark.parametrize(
    "first_beta, expected",
    [
        (0.0, {"000001": (2.0, 3.0, 0.03), "000002": (0.0, 0.0, 0.0)}),
        (None, {"000002": (0.0, 0.0, 0.0)}),
        (np.nan, {"000002": (0.0, 0.0, 0.0)}),
    ],
    ids=["present", "null", "nan"],
)
def test_predict_phase_uses_risk_exposure_when_factor_alias_matches(first_beta, expected):
    class Aliased(ArrowEngine):
        def fetch_factor_range(self, *args, **kwargs):
            return pa.table({**self.keys, "BETA": [2.0, 4.0] * 2, "__risk_BETA": [3.0, 5.0] * 2})

        def fetch_risk_model_range(self, *args, **kwargs):
            risk = pa.table({**self.keys, "BETA": [1.0, 0.0, first_beta, 1.0]})
            return None, risk.take([1, 3, 0, 2])

    result = fetch_predict_phase(
        Aliased(),
        {"BETA": "x", "__risk_BETA": "z"},
        "2026-01-06",
        "1b",
        Universe("hs300"),
        neutralized_risk=["BETA"],
    )
    predict = result["predict"]
    assert result["x_names"] == ["BETA", "__risk_BETA"]
    assert predict["x"].schema == pa.schema([(name, pa.float64()) for name in result["x_names"]])
    assert sorted(predict["code"]) == sorted(expected)
    assert predict["x"].num_rows == len(predict["y"]) == len(expected)
    for code, row, label in zip(predict["code"], predict["x"].to_pylist(), predict["y"]):
        assert (row["BETA"], row["__risk_BETA"], label) == pytest.approx(expected[code])


@pytest.mark.parametrize("alias", ["alpha", "BETA"])
@pytest.mark.parametrize("risk_type", [None, pa.float64()], ids=["inferred", "float64"])
def test_predict_phase_empty_for_all_null_exposure(alias, risk_type):
    class MissingExposure(ArrowEngine):
        def fetch_factor_range(self, *args, **kwargs):
            return pa.table({**self.keys, alias: [2.0, 4.0] * 2, "z": [3.0, 5.0] * 2})

        def fetch_risk_model_range(self, *args, **kwargs):
            beta = pa.array([None] * 4, type=risk_type)
            return None, pa.table({**self.keys, "SIZE": [1.0] * 4, "BETA": beta})

    result = fetch_predict_phase(
        MissingExposure(),
        {alias: "x", "z": "z"},
        "2026-01-06",
        "1b",
        Universe("hs300"),
        neutralized_risk=["SIZE", "BETA"],
    )
    predict = result["predict"]
    assert result["x_names"] == [alias, "z"]
    assert predict["x"].schema == pa.schema([(alias, pa.float64()), ("z", pa.float64())])
    assert predict["x"].num_rows == 0
    assert predict["code"].shape == predict["y"].shape == (0,)


def test_data_package_keeps_candidates_without_forward_labels():
    class Incomplete(ArrowEngine):
        def fetch_dx_return_range(self, *args, **kwargs):
            return super().fetch_dx_return_range(*args, **kwargs).take([1, 2])

    package = fetch_data_package(
        Incomplete(), ["x"], "2026-01-06", "2026-01-06", "1b", Universe("hs300"), 300
    )
    date = Incomplete().dates[-1]
    assert package["predict"]["code"][date].tolist() == ["000001", "000002"]
    assert package["predict"]["x"][date]["x"].to_pylist() == [2.0, 4.0]
    np.testing.assert_allclose(package["predict"]["y"][date].ravel(), [0.03, np.nan])
    assert package["train"]["x"][date]["x"].to_pylist() == [3.0]
    assert package["train"]["y"][date].ravel().tolist() == [0.02]
    assert package["settlement"]["dx"].to_pylist() == [0.03, None]


def test_entire_prediction_date_can_lack_returns():
    class NoLabels(ArrowEngine):
        def fetch_dx_return_range(self, *args, **kwargs):
            return super().fetch_dx_return_range(*args, **kwargs).slice(0, 2)

    args = (NoLabels(), ["x"], "2026-01-05", "2026-01-06", "1b", Universe("hs300"), 300)
    assert prepare_data(*args)[1].num_rows == 2
    assert prepare_data(*args, include_unlabeled=True)[1]["dx"].null_count == 2
    package = fetch_data_package(*args)
    date = args[0].dates[-1]
    assert package["predict"]["code"][date].tolist() == ["000001", "000002"]
    assert np.isnan(package["predict"]["y"][date]).all()


def test_untyped_null_labels_are_preserved_until_the_training_window():
    class Missing(ArrowEngine):
        def fetch_dx_return_range(self, *args, **kwargs):
            return pa.table({**self.keys, "dx": [None] * 4})

    args = (Missing(), ["x"], "2026-01-05", "2026-01-06", "1b", Universe("hs300"), 300)
    labels = prepare_data(*args, include_unlabeled=True)[1]
    assert labels["dx"].type == pa.float64()
    assert labels["dx"].null_count == 4
    with pytest.raises(ValueError, match="No eligible training labels"):
        fetch_data_package(*args)


def test_train_phase_rejects_a_window_without_previous_data():
    class ReferenceOnlyEngine(TimestampUnitEngine):
        def __init__(self):
            super().__init__("us")

        def cast_dates(self, table):
            table = super().cast_dates(table)
            return table.filter(pc.equal(table["trade_date"], pa.scalar(self.dates[1])))

    with pytest.raises(ValueError, match="No previous data"):
        fetch_train_phase(ReferenceOnlyEngine(), ["x"], "2026-01-06", "1b", Universe("hs300"))


@pytest.mark.parametrize("factor_order", [[0, 1, 2, 3], [0, 1, 3, 2]], ids=["original", "swapped"])
@pytest.mark.parametrize(
    "risks, expected_by_code",
    [
        (None, {"000001": (2.0, 0.03), "000002": (4.0, 0.04)}),
        (["BETA"], {"000001": (2.0, 0.03), "000002": (0.0, 0.0)}),
    ],
    ids=["plain", "neutralized"],
)
def test_predict_phase_keeps_reference_date_when_a_prior_label_is_missing(
    risks, expected_by_code, factor_order
):
    class MissingLabelEngine(ArrowEngine):
        def fetch_factor_range(self, universe, factors, dates=None):
            return super().fetch_factor_range(universe, factors, dates).take(factor_order)

        def fetch_dx_return_range(self, universe, dates=None, horizon=0):
            return super().fetch_dx_return_range(universe, dates, horizon).slice(1)

        def fetch_risk_model_range(self, universe, dates=None, risk_model="short"):
            return None, pa.table({**self.keys, "BETA": [1.0, 0.0, 0.0, 1.0]})

    result = fetch_predict_phase(
        MissingLabelEngine(), ["x"], "2026-01-06", "1b", Universe("hs300"), neutralized_risk=risks
    )["predict"]

    codes = result["code"].tolist()
    factors = result["x"]["x"].to_pylist()
    returns = result["y"]
    assert len(codes) == len(factors) == len(returns) == len(expected_by_code)
    assert set(codes) == set(expected_by_code)
    for code, factor, label in zip(codes, factors, returns):
        assert (factor, label) == pytest.approx(expected_by_code[code])


def test_forward_fill_uses_calc_flow_without_duplicate_columns():
    from alphamind.model.data_preparing import _forward_fill

    table = pa.table(
        {
            "trade_date": [
                dt.datetime(2026, 1, 5, tzinfo=dt.timezone.utc),
                dt.datetime(2026, 1, 6, tzinfo=dt.timezone.utc),
                dt.datetime(2026, 1, 7, tzinfo=dt.timezone.utc),
            ],
            "code": ["000001"] * 3,
            "dx": [0.1, None, 0.3],
        }
    )

    result = _forward_fill(table, ["dx"])

    assert result["dx"].to_pylist() == [0.1, 0.1, 0.3]
    assert result.column_names == table.column_names


class LabelEngine:
    def __init__(self, c_dx=0.5, c_feature=100.0):
        sample_date = dt.datetime(2026, 1, 6, tzinfo=dt.timezone.utc)
        keys = {"trade_date": [sample_date] * 7, "code": list("ABCDEFG")}
        self.factors = pa.table({**keys, "x": [1, 3, c_feature, 200, 300, 400, 500]})
        self.factors = self.factors.take([4, 3, 1, 6, 0, 2, 5])
        self.labels = pa.table(
            {
                "trade_date": keys["trade_date"][:6],
                "code": keys["code"][:6],
                "dx": [0.125, 0.25, c_dx, 0.75, 0.75, np.nan],
                "label_end_date": [
                    sample_date.replace(day=day) if day else None for day in (7, 7, 9, 8, None, 7)
                ],
            }
        ).take([2, 4, 0, 5, 1, 3])
        risks = {name: [0.0] * 7 for name in total_risk_factors}
        risks["BETA"] = [11.0, 23.0, 34.0, 45.0, 56.0, 67.0, 78.0]
        self.risks = pa.table({**keys, **risks}).take([6, 1, 3, 5, 4, 2, 0])

    def fetch_factor_range(self, universe, factors, dates):
        return self.factors

    def fetch_dx_return_range(self, universe, dates, horizon, *, include_label_end_date=False):
        return self.labels if include_label_end_date else self.labels.drop(["label_end_date"])

    def fetch_risk_model_range(self, universe, dates, risk_model):
        return None, self.risks

    def train(self, **options):
        return fetch_train_phase(
            self,
            ["x"],
            "2026-01-08",
            "1b",
            Universe("hs300"),
            batch=options.pop("batch", 2),
            label_cutoff="prior_session",
            **options,
        )


@pytest.mark.parametrize("change", [{}, {"c_dx": 2.0}, {"c_feature": -100.0}])
def test_label_cutoff_filters_before_preprocessing(change, monkeypatch, caplog):
    raw_inputs, risk_inputs = [], []

    def demean(values, groups):
        raw_inputs.append(values.tolist())
        return values - values.mean(axis=0)

    def neutralize(risk, values, groups):
        risk_inputs.append(risk.tolist())
        return values

    monkeypatch.setattr("alphamind.data.processing.neutralize", neutralize)
    result = LabelEngine(**change).train(pre_process=[demean], neutralized_risk=["BETA"])
    assert result["x_names"] == ["x"]
    assert result["train"]["x"]["x"].to_pylist() == [-1.0, 1.0]
    assert result["train"]["y"].tolist() == [[-0.0625], [0.0625]]
    assert result["train"]["code"].tolist() == ["A", "B"]
    assert raw_inputs == [[[1.0], [3.0]], [[0.125], [0.25]]]
    assert risk_inputs == [[[11.0], [23.0]], [[11.0], [23.0]]]
    cutoff_logs = [record.message for record in caplog.records if "label_cutoff" in record.message]
    assert len(cutoff_logs) == 1
    assert "immature=2" in cutoff_logs[0] and "missing_or_invalid=3" in cutoff_logs[0]


def test_label_cutoff_uses_scheduled_slots_even_if_empty():
    engine = LabelEngine()
    row = engine.factors.slice(0, 1)
    warm_day = pa.scalar(dt.datetime(2026, 1, 5, tzinfo=dt.timezone.utc))
    for attr in ("factors", "labels", "risks"):
        table = getattr(engine, attr)
        warm_row = table.filter(pa.compute.equal(table["code"], "A")).set_column(
            0, "trade_date", pa.repeat(warm_day, 1)
        )
        if attr == "labels":
            warm_row = warm_row.set_column(3, "label_end_date", row["trade_date"])
        setattr(engine, attr, pa.concat_tables([warm_row, table]))
    assert engine.train(warm_start=1)["train"]["code"].tolist() == ["A", "B"]
    engine.labels = engine.labels.slice(0, 1)
    with pytest.raises(ValueError, match="No eligible samples.*2026-01-08"):
        engine.train(warm_start=1)


@pytest.mark.parametrize(
    "attr,source", [("factors", "Factors"), ("labels", "Labels"), ("risks", "Risk exposures")]
)
@pytest.mark.parametrize("kind", ["duplicate", "null"])
def test_label_cutoff_validates_keys_before_joins(attr, source, kind):
    engine = LabelEngine()
    table = getattr(engine, attr)
    bad_row = table.slice(0, 1).set_column(
        1, "code", pa.array([None if kind == "null" else "UNMATCHED"], type=pa.string())
    )
    extra = [bad_row, bad_row] if kind == "duplicate" else [bad_row]
    setattr(engine, attr, pa.concat_tables([table, *extra]))
    with pytest.raises(ValueError, match=rf"{source} for 2026-01-08.*{kind} key.*code"):
        engine.train()


@pytest.mark.parametrize("end_day", [5, 6])
def test_label_cutoff_rejects_malformed_unmatched_label(end_day):
    engine = LabelEngine()
    bad_row = engine.labels.slice(0, 1).set_column(1, "code", pa.array(["UNMATCHED"]))
    bad_row = bad_row.set_column(
        3, "label_end_date", pa.array([dt.datetime(2026, 1, end_day, tzinfo=dt.timezone.utc)])
    )
    engine.labels = pa.concat_tables([engine.labels, bad_row])
    with pytest.raises(ValueError, match="Malformed label_end_date.*2026-01-08.*UNMATCHED"):
        engine.train()


def test_label_cutoff_rejects_unsupported_targets_and_preserves_old_engine():
    kwargs = {"ref_date": "2026-01-06", "frequency": "1b", "universe": Universe("hs300")}
    legacy = fetch_train_phase(ArrowEngine(), ["x"], **kwargs)
    default = fetch_train_phase(ArrowEngine(), ["x"], **kwargs, label_cutoff=None)
    assert legacy["train"]["x"].equals(default["train"]["x"])
    np.testing.assert_array_equal(legacy["train"]["y"], default["train"]["y"])
    with pytest.raises(ValueError, match="Engine does not support label_end_date.*2026-01-06"):
        fetch_train_phase(ArrowEngine(), ["x"], **kwargs, label_cutoff="prior_session")

    engine = LabelEngine()
    engine.labels = engine.labels.drop(["label_end_date"])
    with pytest.raises(ValueError, match="Missing label_end_date.*2026-01-08"):
        engine.train()
    with pytest.raises(ValueError, match="Custom fit_target.*2026-01-08"):
        engine.train(fit_target=["x"])
    with pytest.raises(ValueError, match="Unknown label_cutoff"):
        fetch_train_phase(engine, ["x"], **kwargs, label_cutoff="other")


@pytest.mark.parametrize("batch", [0, True, 1.5])
def test_label_cutoff_rejects_invalid_batch(batch):
    with pytest.raises(ValueError, match="positive integer batch"):
        LabelEngine().train(batch=batch)


def test_label_cutoff_reaches_normal_composer_training(monkeypatch):
    from alphamind.api import Composer, DataMeta, LinearRegression

    monkeypatch.setattr("alphamind.model.composer.SqlEngine", lambda _: LabelEngine())
    model = LinearRegression(features={"x": "x"}, fit_intercept=True)
    meta = DataMeta("1b", Universe("hs300"), 2, label_cutoff="prior_session")
    _, x, y = Composer(model, meta).train("2026-01-08")
    assert x["x"].to_pylist() == [1.0, 3.0]
    assert y.tolist() == [[0.125], [0.25]]


def test_label_cutoff_preserves_backward_month_end_schedule():
    engine = LabelEngine()
    original_fetch = engine.fetch_factor_range
    observed = []

    def fetch(universe, factors, dates):
        observed.extend(dates)
        return original_fetch(universe, factors, dates)

    engine.fetch_factor_range = fetch
    sample = pa.scalar(dt.datetime(2026, 1, 27, tzinfo=dt.timezone.utc))
    end = pa.scalar(dt.datetime(2026, 2, 27, tzinfo=dt.timezone.utc))
    for name in ("factors", "labels", "risks"):
        rows = getattr(engine, name)
        rows = rows.set_column(0, "trade_date", pa.repeat(sample, rows.num_rows))
        if name == "labels":
            rows = rows.set_column(3, "label_end_date", pa.repeat(end, rows.num_rows))
        setattr(engine, name, rows)
    result = fetch_train_phase(
        engine,
        ["x"],
        dt.datetime(2026, 3, 31, tzinfo=dt.timezone.utc),
        "1m",
        Universe("hs300"),
        batch=2,
        label_cutoff="prior_session",
    )
    assert observed == ["2026-01-27", "2026-02-27", "2026-03-31"]
    assert result["train"]["code"].tolist() == ["A", "B", "C", "D", "E"]


def test_label_cutoff_reaches_strategy_workers(monkeypatch):
    from alphamind.api import DataMeta, LinearRegression
    from alphamind.strategy.strategy import Strategy

    class LocalDaskClient:
        def map(self, worker, dates):
            return [worker(day) for day in dates]

        def gather(self, futures):
            return futures

    monkeypatch.setattr("alphamind.model.composer.SqlEngine", lambda _: LabelEngine())
    monkeypatch.setattr("alphamind.strategy.strategy.SqlEngine", lambda _: None)
    universe = Universe("hs300")
    model = LinearRegression(features={"x": "x"}, fit_intercept=True)
    meta = DataMeta("1b", universe, 2, label_cutoff="prior_session")
    strategy = Strategy(
        model, meta, universe, "2026-01-08", "2026-01-08", "1b", dask_client=LocalDaskClient()
    )
    day = dt.datetime(2026, 1, 8, tzinfo=dt.timezone.utc)
    strategy.total_data = pa.table({"trade_date": [day]})
    strategy.prepare_backtest_models()
    np.testing.assert_allclose(
        strategy.alpha_models[day].predict(pa.table({"x": [1.0, 3.0]})),
        [0.125, 0.25],
    )


def test_label_cutoff_uses_actual_risk_when_factor_alias_matches(monkeypatch):
    engine = LabelEngine()
    engine.factors = engine.factors.rename_columns(["trade_date", "code", "BETA"])
    exposures = []

    def capture(risks, values, groups):
        exposures.append(risks.tolist())
        return values

    monkeypatch.setattr("alphamind.data.processing.neutralize", capture)
    result = fetch_train_phase(
        engine,
        {"BETA": "x"},
        "2026-01-08",
        "1b",
        Universe("hs300"),
        batch=2,
        label_cutoff="prior_session",
        neutralized_risk=["BETA"],
    )["train"]
    assert result["code"].tolist() == ["A", "B"]
    assert result["x"]["BETA"].to_pylist() == [1.0, 3.0]
    assert exposures == [[[11.0], [23.0]], [[11.0], [23.0]]]


@pytest.mark.parametrize("day", [6, 7])
def test_label_cutoff_rejects_non_midnight_end_date(day):
    engine = LabelEngine()
    end_dates = engine.labels["label_end_date"].to_pylist()
    row = engine.labels["code"].to_pylist().index("A")
    end_dates[row] = dt.datetime(2026, 1, day, 12, tzinfo=dt.timezone.utc)
    engine.labels = engine.labels.set_column(3, "label_end_date", pa.array(end_dates))
    with pytest.raises(ValueError, match="Malformed label_end_date.*2026-01-08"):
        engine.train()


def test_sql_early_stopping_separates_preprocessing_and_mature_training(monkeypatch):
    from alphamind.api import DataMeta, XGBTrainer, train_model

    engine = LabelEngine()
    dates = [dt.datetime(2026, 1, d, tzinfo=dt.timezone.utc) for d in (5, 6, 7, 8)]
    keys = {"trade_date": [d for d in dates for _ in range(2)], "code": list("AB") * 4}
    engine.factors = pa.table({**keys, "x": [1.0, 2.0, 3.0, 4.0, 51.0, 52.0, 71.0, 72.0]})
    engine.labels = pa.table(
        {
            **keys,
            "dx": [1.0, 2.0] * 4,
            "label_end_date": [d + dt.timedelta(days=1) for d in keys["trade_date"]],
        }
    )
    engine.risks = pa.table({**keys, **{name: [0.0] * 8 for name in total_risk_factors}})
    monkeypatch.setattr("alphamind.model.composer.SqlEngine", lambda url: engine)
    inputs = []

    def process(values, groups):
        inputs.append(values[:, 0].tolist())
        return values

    meta = DataMeta(
        "1b", Universe("hs300"), batch=5, label_cutoff="prior_session", pre_process=[process]
    )
    model = XGBTrainer(
        features=["x"],
        objective="reg:squarederror",
        eval_sample=0.25,
        early_stopping_rounds=2,
        n_estimators=3,
    )
    fitted, x, y = train_model("2026-01-12", model, meta)
    assert x["x"].to_pylist() == [1.0, 2.0, 3.0, 4.0]
    assert y.shape == (4, 1)
    assert inputs == [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 1.0, 2.0], [71.0, 72.0], [1.0, 2.0]]
    assert fitted.validation_start.day == 8
    assert fitted.eval_sample == model.eval_sample == 0.25

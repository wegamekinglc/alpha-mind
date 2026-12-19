import datetime as dt

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import sqlalchemy as sa

from alphamind.data.arrow import with_column
from alphamind.data.dbmodel.models.postgres import (
    IndexComponent,
    IndexMarket,
    Industry,
    Market,
    RiskCovShort,
    RiskExposure,
    SpecificRiskShort,
    Universe,
)
from alphamind.data.engines.sqlengine.constants import total_risk_factors
from alphamind.data.engines.sqlengine.postgres import SqlEngine
from alphamind.data.engines.sqlengine.repository import ArrowSQLRepository
from alphamind.data.engines.universe import Universe as UniverseQuery
from alphamind.data.standardize import standardize
from alphamind.data.transformer import Transformer
from alphamind.formula import MA, SHIFT, CSQuantiles, CSRank, CSTopN

DATES = [dt.datetime(2026, 1, day) for day in (5, 6, 7, 8)]
CODES = [1, 2]


def repeated(values):
    return [value for value in values for _ in CODES]


def test_factor_range_uses_membership_at_each_cross_section(postgres_schema_database):
    with SqlEngine(postgres_schema_database, factor_tables=["factor_momentum"]) as engine:
        with engine.engine.begin() as connection:
            connection.execute(
                sa.update(Universe)
                .where(Universe.code == 1, Universe.trade_date == DATES[0])
                .values(hs300=0)
            )
            connection.execute(sa.update(factor_table()).values(sector="Bank"))
        factors = {
            "rank": CSRank("EMA5D"),
            "percentile": CSQuantiles("EMA5D"),
            "top": CSTopN("EMA5D", 1),
            "ma_rank": CSRank(MA(2, "EMA5D")),
            "lag": SHIFT("EMA5D", 1),
        }
        universe = UniverseQuery("hs300")
        first = engine.fetch_factor_range(universe, factors, dates=DATES[:1])
        full = engine.fetch_factor_range(universe, factors, dates=DATES).sort_by(
            [("trade_date", "ascending"), ("code", "ascending")]
        )
        assert first.equals(full.slice(0, 1))
        assert full["rank"].to_pylist()[:3] == [1.0, 1.0, 2.0]
        assert full["lag"].to_pylist()[:3] == [None, 1.0, 3.0]
        assert full["ma_rank"].to_pylist()[:3] == [None, 1.0, 2.0]
        lagged = engine.fetch_factor_range(
            universe, {"lag_rank": SHIFT(CSRank("EMA5D"), 1)}, dates=DATES
        ).sort_by([("trade_date", "ascending"), ("code", "ascending")])
        assert lagged["lag_rank"].to_pylist()[:3] == [None, None, 1.0]

        with engine.engine.begin() as connection:
            connection.execute(
                sa.update(Universe)
                .where(Universe.code == 1, Universe.trade_date == DATES[2])
                .values(hs300=0)
            )
        reentry = engine.fetch_factor_range(
            universe,
            {"mean_rank": MA(2, CSRank("EMA5D", groups="sector")), "lag": SHIFT("EMA5D", 1)},
            dates=DATES,
        ).sort_by([("trade_date", "ascending"), ("code", "ascending")])
        assert reentry["mean_rank"].to_pylist() == [None, None, 1.5, 1.5, None, 1.5]
        assert reentry["lag"].to_pylist()[-2:] == [3.0, 5.0]


def factor_table():
    return sa.Table(
        "factor_momentum",
        sa.MetaData(),
        sa.Column("trade_date", sa.DateTime, primary_key=True),
        sa.Column("code", sa.BigInteger, primary_key=True),
        sa.Column("EMA5D", sa.Float(53)),
        sa.Column("sector", sa.String),
    )


def with_dates(columns, dates=DATES):
    return pa.table({"trade_date": repeated(dates), "code": CODES * len(dates), **columns})


@pytest.fixture
def postgres_schema_database(tmp_path):
    url = "sqlite+pysqlite:///" + str(tmp_path / "postgres.sqlite")
    engine = sa.create_engine(url)
    for model in (
        Market,
        Universe,
        IndexMarket,
        Industry,
        RiskCovShort,
        RiskExposure,
        SpecificRiskShort,
        IndexComponent,
    ):
        model.__table__.create(engine)
    factor_table().create(engine)
    repository = ArrowSQLRepository(engine=engine)
    repository.write(
        Market,
        with_dates(
            {
                "chgPct": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
                "secShortName": ["A", "B"] * 4,
                "isOpen": [1] * 8,
            }
        ),
    )
    repository.write(Universe, with_dates({"hs300": [1] * 8}))
    repository.write(
        factor_table(),
        with_dates(
            {
                "EMA5D": [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0],
                "sector": ["Y", "X", "Y", "X", "Y", None, "Y", "X"],
            }
        ),
    )
    repository.write(
        IndexMarket,
        pa.table({"trade_date": DATES, "indexCode": [300] * 4, "chgPct": [0.01, 0.02, 0.03, 0.04]}),
    )
    repository.write(
        Industry,
        with_dates(
            {
                "industry": ["申万行业分类修订"] * 8,
                "industryID": [1, 2] * 4,
                "industryID1": [1, 2] * 4,
                "industryName1": ["Bank", "Auto"] * 4,
            }
        ),
    )
    covariance = {
        "trade_date": repeated(DATES),
        "FactorID": [1, 2] * 4,
        "Factor": ["BETA", "SIZE"] * 4,
        "BETA": [4.0, 1.0] * 4,
        "SIZE": [1.0, 9.0] * 4,
    }
    for name in total_risk_factors:
        covariance.setdefault(name, [0.0] * 8)
    repository.write(RiskCovShort, pa.table(covariance))
    exposure = {
        "trade_date": repeated(DATES),
        "code": CODES * 4,
        "BETA": [1.0, 0.5] * 4,
        "SIZE": [2.0, 1.0] * 4,
    }
    for name in total_risk_factors:
        exposure.setdefault(name, [0.0] * 8)
    repository.write(RiskExposure, pa.table(exposure))
    repository.write(SpecificRiskShort, with_dates({"SRISK": [10.0, 20.0] * 4}))
    repository.write(
        IndexComponent, with_dates({"indexCode": [300] * 8, "weight": [60.0, 40.0] * 4})
    )
    engine.dispose()
    return url


class NegatingTransformer(Transformer):
    def transform(self, group_name, data):
        result = super().transform(group_name, data)
        return with_column(result, "raw", pc.negate(result["raw"]))


@pytest.mark.parametrize("negate", [False, True], ids=["default", "transform-override"])
@pytest.mark.parametrize(
    "day, raw, lag, mean, change, names",
    [
        (
            1,
            [1.0, 3.0, 2.0, 4.0],
            [None, None, 1.0, 3.0],
            [None, None, 1.5, 3.5],
            [0.01, 0.02, 0.03, 0.04],
            ["A", "B", "A", "B"],
        ),
        (
            3,
            [3.0, 4.0, 6.0],
            [None, 3.0, None],
            [None, 3.5, None],
            [0.05, 0.07, 0.08],
            ["A", "A", "B"],
        ),
    ],
    ids=["reversed-sectors", "null-sector"],
)
def test_fetch_factor_aligns_sector_windows_with_market_rows(
    postgres_schema_database, day, raw, lag, mean, change, names, negate
):
    factors = {
        "raw": "EMA5D",
        "lag": SHIFT("EMA5D", 1),
        "mean": MA(2, "EMA5D"),
        "rank": CSRank("EMA5D", groups="sector"),
    }
    if negate:
        factors = NegatingTransformer(factors)
        raw = [-value for value in raw]
    dates = DATES[day - 1 : day + 1]
    with SqlEngine(postgres_schema_database, factor_tables=["factor_momentum"]) as engine:
        result = engine.fetch_factor(DATES[day], factors, CODES, warm_start=1)
        panel = engine.fetch_factor_range(UniverseQuery("hs300"), factors, dates=dates)

    first, second = [date.replace(tzinfo=dt.timezone.utc) for date in dates]
    assert panel.to_pydict() == {
        "trade_date": [first] * (len(names) - 2) + [second] * 2,
        "code": [1 if name == "A" else 2 for name in names],
        "lag": lag,
        "mean": mean,
        "rank": [1.0] * len(names),
        "raw": raw,
        "chgPct": change,
        "secShortName": names,
    }
    assert result.equals(panel.slice(len(names) - 2))


def test_fetch_factor_preserves_types_when_all_sector_keys_are_null(postgres_schema_database):
    factors = {"industry": "sector", "rank": CSRank("EMA5D", groups="sector")}
    with SqlEngine(postgres_schema_database, factor_tables=["factor_momentum"]) as engine:
        result = engine.fetch_factor(DATES[2], factors, [2])

    assert result.num_rows == 0
    assert result["industry"].type == pa.string()
    assert result["rank"].type == pa.float64()


def test_postgres_factor_return_and_index_pipeline(postgres_schema_database):
    engine = SqlEngine(postgres_schema_database, factor_tables=["factor_momentum"])
    universe = UniverseQuery("hs300")
    dates = DATES
    factors = engine.fetch_factor(
        DATES[1], {"lag": SHIFT("EMA5D", 1), "rank": CSRank("EMA5D")}, CODES, warm_start=1
    )
    assert factors["lag"].to_pylist() == [1.0, 3.0]
    assert factors["rank"].to_pylist() == [1.0, 2.0]
    assert engine.fetch_factor_range(universe, ["EMA5D"], dates=dates).num_rows == 8
    assert engine.fetch_factor_range_forward(universe, ["EMA5D"], dates=dates).num_rows == 6

    returns = engine.fetch_dx_return(DATES[0], CODES)
    np.testing.assert_allclose(returns["dx"].to_pylist(), np.log1p([0.03, 0.04]))
    assert engine.fetch_dx_return_index(DATES[0], 300).num_rows == 1
    assert engine.fetch_dx_return_index_range(300, dates=dates).num_rows == 3
    assert engine.fetch_dx_return_range(universe, dates=dates, benchmark=300).num_rows == 6
    assert (
        engine.fetch_dx_return_range(universe, start_date=dates[0], end_date=dates[-1]).num_rows
        == 6
    )

    neutralized = engine.fetch_dx_return(
        DATES[0],
        CODES,
        neutralized_risks=["BETA"],
        pre_process=[standardize],
        post_process=[standardize],
    )
    assert neutralized.num_rows == 2
    assert np.isfinite(neutralized["dx"].to_pylist()).all()


def test_postgres_risk_industry_benchmark_and_status(postgres_schema_database):
    engine = SqlEngine(postgres_schema_database, factor_tables=["factor_momentum"])
    universe = UniverseQuery("hs300")
    dates = DATES[:2]

    industry = engine.fetch_industry_matrix(DATES[0], CODES, category="sw_adj")
    assert industry["Bank"].to_pylist() == [1.0, 0.0]
    assert (
        engine.fetch_industry_matrix_range(universe, dates=dates, category="sw_adj").num_rows == 4
    )
    model, covariance, exposure = engine.fetch_risk_model(DATES[0], CODES, model_type="factor")
    assert covariance.num_rows == 2
    assert exposure.num_rows == 2
    np.testing.assert_array_equal(model.get_risk_profile(CODES)["idsync"], [0.01, 0.04])
    models, covariance, exposure = engine.fetch_risk_model_range(
        universe, dates=dates, model_type="factor", excluded=["SIZE"]
    )
    assert len(models) == 2
    assert "SIZE" not in exposure.column_names

    assert engine.fetch_benchmark(DATES[0], 300)["weight"].to_pylist() == [0.6, 0.4]
    assert engine.fetch_benchmark(DATES[0], 300, codes=[1, 3])["weight"].to_pylist() == [0.6, 0.0]
    assert engine.fetch_benchmark_range(300, dates=dates).num_rows == 4
    assert engine.fetch_trade_status(DATES[0], CODES, offset=1)["is_open"].to_pylist() == [1, 1]
    assert engine.fetch_trade_status_range(universe, dates=dates, offset=1).num_rows == 4


def test_postgres_fetch_data_packages(postgres_schema_database):
    engine = SqlEngine(postgres_schema_database, factor_tables=["factor_momentum"])
    universe = UniverseQuery("hs300")
    dates = DATES[:2]
    factors = {"rank": CSRank("EMA5D")}

    package = engine.fetch_data(DATES[0], factors, CODES, benchmark=300, industry="sw_adj")
    assert set(package) == {"factor", "benchmark", "risk_cov"}
    assert package["factor"].num_rows == 2
    assert package["factor"]["weight"].to_pylist() == [0.6, 0.4]
    assert "industry" in package["factor"].column_names

    package = engine.fetch_data_range(
        universe,
        factors,
        dates=dates,
        benchmark=300,
        external_data=with_dates({"external": [1.0] * 8}),
        industry="sw_adj",
    )
    assert set(package) == {"factor", "benchmark", "risk_cov"}
    assert package["factor"].num_rows == 4
    assert package["factor"]["weight"].to_pylist() == [0.6, 0.4] * 2

    factors_only = engine.fetch_data_range(
        universe, ["EMA5D"], dates=dates, benchmark=None, risk_model=None, industry="sw_adj"
    )
    assert set(factors_only) == {"factor"}

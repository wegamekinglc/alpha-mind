import datetime as dt
import os

import numpy as np
import pyarrow as pa
import pytest
import sqlalchemy as sa

from alphamind.api import fetch_train_phase
from alphamind.data.arrow import read_sql
from alphamind.data.dbmodel.models.postgres import (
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
from alphamind.formula import SHIFT, CSRank

POSTGRES_URI = os.environ.get("ALPHAMIND_POSTGRES_URI")


@pytest.mark.integration
@pytest.mark.skipif(POSTGRES_URI is None, reason="requires ALPHAMIND_POSTGRES_URI")
def test_postgres_live_arrow_pipeline_and_upsert():
    engine = sa.create_engine(POSTGRES_URI)
    factor = sa.Table(
        "factor_momentum",
        sa.MetaData(),
        sa.Column("trade_date", sa.DateTime, primary_key=True),
        sa.Column("code", sa.BigInteger, primary_key=True),
        sa.Column("EMA5D", sa.Float(53)),
    )
    with engine.begin() as connection:
        factor.drop(connection, checkfirst=True)
        for model in (Market, Universe):
            model.__table__.drop(connection, checkfirst=True)
            model.__table__.create(connection)
        factor.create(connection)

    repository = ArrowSQLRepository(engine=engine)
    dates = [dt.datetime(2026, 1, 5), dt.datetime(2026, 1, 6)]
    repository.write(
        Market,
        pa.table(
            {
                "trade_date": [dates[0], dates[0], dates[1], dates[1]],
                "code": [1, 2, 1, 2],
                "chgPct": [0.01, 0.02, 0.03, 0.04],
                "secShortName": ["A", "B", "A", "B"],
                "isOpen": [1, 1, 1, 1],
            }
        ),
    )
    repository.write(
        Universe,
        pa.table(
            {
                "trade_date": [dates[0], dates[0]],
                "code": [1, 2],
                "hs300": [1, 1],
            }
        ),
    )
    repository.write(
        factor,
        pa.table(
            {
                "trade_date": [dates[0], dates[0], dates[1], dates[1]],
                "code": [1, 2, 1, 2],
                "EMA5D": [1.0, 3.0, 2.0, 4.0],
            }
        ),
    )

    with SqlEngine(POSTGRES_URI, factor_tables=["factor_momentum"]) as sql:
        assert sql.fetch_codes(dates[0].strftime("%Y-%m-%d"), UniverseQuery("hs300")) == [1, 2]
        factors = sql.fetch_factor(
            dates[1].strftime("%Y-%m-%d"),
            {"lag": SHIFT("EMA5D", 1), "rank": CSRank("EMA5D")},
            [1, 2],
            warm_start=1,
        )
        assert factors["lag"].to_pylist() == [1.0, 3.0]
        assert factors["rank"].to_pylist() == [1.0, 2.0]
        assert sql.fetch_dx_return(dates[0].strftime("%Y-%m-%d"), [1, 2]).num_rows == 2

    updated = pa.table({"trade_date": [dates[1]], "code": [1], "chgPct": [0.035]})
    assert repository.write(Market, updated, mode="upsert") == 1
    loaded = repository.read(Market, columns=["trade_date", "code", "chgPct"])
    loaded = loaded.sort_by([("trade_date", "ascending"), ("code", "ascending")])
    assert loaded["chgPct"].to_pylist() == [0.01, 0.02, 0.035, 0.04]
    engine.dispose()


@pytest.fixture(scope="module")
def postgres_range_data():
    dates = [dt.datetime(2026, 1, day) for day in range(12, 17)]
    codes = [91, 92]
    prices = [
        (0, 91, 1.0, 0.0),
        (0, 92, 2.0, 0.0),
        (1, 91, 3.0, 0.7),
        (1, 92, 4.0, 0.8),
        (2, 91, 5.0, 0.02),
        (3, 91, 6.0, 0.03),
        (3, 92, 7.0, 0.04),
        (4, 91, 8.0, 0.12),
        (4, 92, 9.0, 0.05),
    ]
    keys = [{"trade_date": day, "code": code} for day in dates[:2] for code in codes]
    wide_key = {"trade_date": dates[0], "code": 2**32 + codes[0]}
    rows = {
        Market: [
            {
                "trade_date": dates[index],
                "code": code,
                "closePrice": price,
                "chgPct": change,
                "isOpen": 1,
            }
            for index, code, price, change in prices
        ],
        Universe: [dict(key, hs300=1) for key in [*keys, wide_key]],
        RiskExposure: [{**key, **dict.fromkeys(total_risk_factors, 1)} for key in keys],
        SpecificRiskShort: [dict(key, SRISK=1.0) for key in keys],
        Industry: [
            dict(key, industry="申万行业分类", industryID=1, industryID1=1, industryName1="Bank")
            for key in keys
        ],
    }
    with SqlEngine(POSTGRES_URI, factor_tables=[]) as engine:
        with engine.engine.begin() as connection:
            for model in (*rows, RiskCovShort):
                model.__table__.create(connection, checkfirst=True)
            for model, records in rows.items():
                connection.execute(model.__table__.insert(), records)
        try:
            # ConnectorX 0.3 maps PostgreSQL INTEGER to int64, while 0.4 uses int32.
            source_query = sa.select(Market.code).where(Market.code.in_(codes)).limit(1)
            code_type = read_sql(source_query, engine.engine)["code"].type
            yield engine, dates, codes, code_type
        finally:
            with engine.engine.begin() as connection:
                for model, records in rows.items():
                    table = model.__table__
                    primary_key = list(table.primary_key.columns)
                    values = [tuple(row[column.key] for column in primary_key) for row in records]
                    connection.execute(table.delete().where(sa.tuple_(*primary_key).in_(values)))


@pytest.mark.integration
@pytest.mark.skipif(POSTGRES_URI is None, reason="requires ALPHAMIND_POSTGRES_URI")
def test_postgres_live_range_label_key_types(postgres_range_data):
    engine, dates, codes, code_type = postgres_range_data
    universe = UniverseQuery("hs300")
    options = {"dates": dates[:2], "horizon": 1, "offset": 1}
    membership = engine.fetch_codes_range(universe, dates=dates[:2])
    assert membership["code"].type == pa.int64()
    assert 2**32 + codes[0] in membership["code"].to_pylist()

    labeled = engine.fetch_dx_return_range(universe, **options, include_label_end_date=True)
    legacy = engine.fetch_dx_return_range(universe, **options)
    bounded = engine.fetch_dx_return_range(
        universe,
        start_date=dates[0],
        end_date=dates[1],
        horizon=1,
        offset=1,
        include_label_end_date=True,
    )

    assert labeled.equals(bounded)
    assert labeled.drop(["label_end_date"]).equals(legacy)
    assert labeled["code"].type == legacy["code"].type == code_type
    assert labeled["trade_date"].type == labeled["label_end_date"].type == pa.timestamp("us", "UTC")
    assert labeled["code"].to_pylist() == [*codes, codes[0]]
    assert [day.day for day in labeled["label_end_date"].to_pylist()] == [15, 16, 16]
    np.testing.assert_allclose(
        labeled["dx"].to_numpy(), np.log1p([0.02, 0.04, 0.03]) + np.log1p([0.03, 0.05, 0.12])
    )


@pytest.mark.integration
@pytest.mark.skipif(POSTGRES_URI is None, reason="requires ALPHAMIND_POSTGRES_URI")
@pytest.mark.parametrize("source", ["factor", "risk", "industry", "trade_status"])
def test_postgres_live_range_key_types(postgres_range_data, source):
    engine, dates, codes, code_type = postgres_range_data
    universe = UniverseQuery("hs300")
    dates = dates[:2]
    if source == "factor":
        result = engine.fetch_factor_range(universe, ["closePrice"], dates=dates)
    elif source == "risk":
        _, result = engine.fetch_risk_model_range(universe, dates=dates)
    elif source == "industry":
        result = engine.fetch_industry_range(universe, dates=dates)
    else:
        result = engine.fetch_trade_status_range(universe, dates=dates, offset=1)
    assert result["code"].type == code_type
    assert result["trade_date"].type == pa.timestamp("us", "UTC")
    expected = [(day.replace(tzinfo=dt.timezone.utc), code) for day in dates for code in codes]
    if source == "trade_status":
        expected.pop()  # The second code has no next observation before the range boundary.
    assert sorted(zip(result["trade_date"].to_pylist(), result["code"].to_pylist())) == expected


@pytest.mark.integration
@pytest.mark.skipif(POSTGRES_URI is None, reason="requires ALPHAMIND_POSTGRES_URI")
def test_postgres_live_strict_training(postgres_range_data):
    engine, _, codes, code_type = postgres_range_data
    result = fetch_train_phase(
        engine,
        ["closePrice"],
        "2026-01-15",
        "1b",
        UniverseQuery("hs300"),
        batch=3,
        label_cutoff="prior_session",
    )["train"]
    assert pa.array(result["code"]).type == code_type
    assert result["code"].tolist() == [*codes, codes[0]]
    assert result["x"]["closePrice"].to_pylist() == [1.0, 2.0, 3.0]
    np.testing.assert_allclose(result["y"].ravel(), np.log1p([0.7, 0.8, 0.02]))

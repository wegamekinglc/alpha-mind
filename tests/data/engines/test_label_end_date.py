import datetime as dt
import math

import pyarrow as pa
import pytest

from alphamind.data.engines.sqlengine import mysql, postgres
from alphamind.data.engines.sqlengine.repository import ArrowSQLRepository
from alphamind.data.engines.universe import Universe


@pytest.mark.parametrize(
    "backend,codes,scale", [(mysql, ["000001", "000002"], 100.0), (postgres, [1, 2], 1.0)]
)
def test_label_end_date_follows_actual_return_window(tmp_path, backend, codes, scale):
    url = f"sqlite+pysqlite:///{tmp_path / 'label_window.sqlite'}"
    with backend.SqlEngine(url, factor_tables=[]) as engine:
        market = engine.models.Market
        universe_table = engine.models.Universe
        for model in (market, universe_table):
            model.__table__.create(engine.engine)
        calendar_days = [dt.datetime(2026, 1, day) for day in (5, 6, 7, 8, 9)]
        dates_a = calendar_days
        dates_b = [day for day in calendar_days if day.day != 7]
        fixture_codes = pa.array([codes[0]] * len(dates_a) + [codes[1]] * len(dates_b))
        market_rows = {
            "trade_date": dates_a + dates_b,
            "code": fixture_codes,
            "chgPct": [value * scale for value in (0, 0.7, 0.02, 0.03, 0.12, 0, 0.8, 0.04, 0.05)],
        }
        universe_rows = {
            "trade_date": calendar_days[:2] * 2,
            "code": codes[:1] * 2 + codes[1:] * 2,
            "hs300": [1] * 4,
        }
        if backend is mysql:
            market_rows.update(flag=[1] * len(fixture_codes), is_valid=[1] * len(fixture_codes))
            universe_rows["flag"] = [1] * 4
        repository = ArrowSQLRepository(engine=engine.engine)
        repository.write(market, pa.table(market_rows))
        repository.write(universe_table, pa.table(universe_rows))

        dates = [day.date() for day in calendar_days[:2]] if backend is mysql else calendar_days[:2]
        options = {"dates": dates, "horizon": 1, "offset": 1}
        universe = Universe("hs300")
        result = engine.fetch_dx_return_range(universe, **options, include_label_end_date=True)
        legacy = engine.fetch_dx_return_range(universe, **options)
        assert result.drop(["label_end_date"]).equals(legacy)
        assert result["code"].type == legacy["code"].type == fixture_codes.type
        assert (
            result["trade_date"].type == result["label_end_date"].type == pa.timestamp("us", "UTC")
        )
        assert result["code"].to_pylist()[:2] == codes
        windows = engine.fetch_dx_return_range(universe, **options, include_label_window=True)
        assert windows.drop(["label_start"]).equals(result)
        assert [day.day for day in windows["label_start"].to_pylist()[:2]] == [7, 8]
        with pytest.raises(ValueError, match="absolute returns"):
            engine.fetch_dx_return_range(
                universe, **options, benchmark=300, include_label_window=True
            )
        assert [day.day for day in result["label_end_date"].to_pylist()[:2]] == [8, 9]
        assert result["dx"].to_pylist()[:2] == pytest.approx(
            [math.log1p(0.02) + math.log1p(0.03), math.log1p(0.04) + math.log1p(0.05)]
        )
        with pytest.raises(ValueError, match="absolute returns"):
            engine.fetch_dx_return_range(
                universe, **options, benchmark=300, include_label_end_date=True
            )
        held = engine.fetch_dx_return(
            dates[0],
            codes,
            horizon=1,
            offset=1,
            expiry_date=calendar_days[-1],
            include_label_end_date=True,
        )
        assert held.equals(result.slice(0, 2).drop(["trade_date"]))
        first = engine.fetch_dx_return(
            "2026-01-05", codes[:1], horizon=1, offset=1, include_label_end_date=True
        )
        assert first.equals(held.slice(0, 1))
        with pytest.raises(ValueError, match="absolute returns"):
            engine.fetch_dx_return(dates[0], codes, benchmark=300, include_label_end_date=True)

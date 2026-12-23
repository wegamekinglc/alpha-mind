"""Deterministic in-memory inputs for strategy preparation and execution."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from alphamind.data.engines.universe import Universe
from alphamind.model.composer import DataMeta
from alphamind.model.linearmodel import ConstLinearModel
from alphamind.strategy.strategy import RunningSetting, Strategy


def strategy_operation(size, *, prepare):
    universe = Universe("hs300")
    meta = DataMeta("1b", universe, 1, data_source="sqlite+pysqlite:///:memory:")
    model = ConstLinearModel(features=["x"], weights={"x": 1.0})
    strategy = Strategy(model, meta, universe, "2026-01-05", "2026-07-01", "1b")

    width = (size + 99) // 100
    day, code = np.divmod(np.arange(size), width)
    n_days = int(day[-1]) + 1
    calendar = np.array(strategy.dates[: n_days + 1], dtype="datetime64[us]")
    dates = pa.array(calendar, type=pa.timestamp("us", tz="UTC"))
    strategy.dates = strategy.dates[:n_days]
    codes = pa.array([f"{i:06d}" for i in range(width)])
    keys = pa.table({"trade_date": dates.take(day), "code": codes.take(code)})
    factors = keys.append_column("x", pa.array(((code + day) % width + 1).astype(float)))
    industries = keys.append_column("industry_name", pa.repeat("Bank", size))
    benchmark = keys.append_column("weight", pa.array(1.0 / np.bincount(day)[day]))
    risk = keys.append_column("BETA", pa.repeat(1.0, size))
    returns = keys.append_column("dx", pa.array(np.log1p((code % 9 - 3) * 0.001)))
    returns = returns.append_column("label_end_date", dates.take(day + 1))
    index = pa.table({"trade_date": dates[:-1], "dx": np.zeros(n_days)})
    sessions = dates[:-1].to_pylist()
    risk_model = SimpleNamespace(get_risk_profile=lambda codes: {})
    risks = dict.fromkeys(sessions, risk_model)
    strategy.alpha_models = dict.fromkeys(sessions, model)
    strategy.engine = SimpleNamespace(
        fetch_factor_range=lambda *a, **kw: factors,
        fetch_industry_matrix_range=lambda *a, **kw: industries,
        fetch_benchmark_range=lambda **kw: benchmark,
        fetch_risk_model_range=lambda *a, **kw: (risks, None, risk),
        fetch_dx_return_range=lambda *a, **kw: returns,
        fetch_dx_return_index_range=lambda *a, **kw: index,
    )

    def prepare_data():
        strategy.prepare_backtest_data()
        return strategy.total_data

    if prepare:
        return prepare_data
    prepare_data()
    return partial(strategy.run, RunningSetting(bounds={}, rebalance_method="ls"))

"""Deterministic Arrow inputs prepared outside each research benchmark."""

from functools import partial

import numpy as np
import pyarrow as pa

from alphamind.analysis.experiments import out_of_sample_importance
from alphamind.analysis.reporting import portfolio_report
from alphamind.analysis.selection import probability_of_backtest_overfitting
from alphamind.data.transformer import Transformer
from alphamind.formula import SHIFT, CSRank
from alphamind.model.evaluation import run_cpcv, run_walk_forward
from alphamind.model.labeling import triple_barrier_labels
from alphamind.model.linearmodel import LinearRegression
from alphamind.model.sampling import sample_uniqueness
from alphamind.portfolio.hrp import hierarchical_risk_parity


def _dates(offsets):
    days = np.datetime64("2020-01-01") + offsets.astype("timedelta64[D]")
    return pa.array(days.astype("datetime64[us]"), type=pa.timestamp("us", tz="UTC"))


def _panel(size, *, horizon=3):
    # Fill by security so remainder rows add a partial history for the last name.
    rng = np.random.default_rng(42)
    codes, day = np.divmod(np.arange(size), 24)
    x, y = rng.normal(size=(2, size))
    panel = pa.table(
        {
            "trade_date": _dates(day),
            "code": codes,
            "label_start": _dates(day + 1),
            "label_end_date": _dates(day + horizon),
            "x": x,
            "y": y,
            "dx": 0.003 * x + 0.001 * y + rng.normal(scale=0.01, size=size),
        }
    )
    return panel.take(rng.permutation(size))


def _membership(size):
    panel = _panel(size)
    codes = panel["code"].to_numpy()
    panel = panel.append_column("sector", pa.array(codes % 3))
    panel = panel.append_column("member", pa.array(np.arange(size) % 7 != 6))
    rank = CSRank("x", groups="sector")
    transformer = Transformer({"rank": rank, "lag_rank": SHIFT(rank, 1)})
    return partial(transformer.transform, "code", panel, membership="member")


def _model_case(size, operation, **settings):
    panel = _panel(size)
    model = LinearRegression(features=["x", "y"])
    return partial(operation, panel, model, **settings)


def _barriers(size):
    panel = _panel(size)
    events = panel.select(["trade_date", "code"])
    prices = events.append_column("close", pa.array(100 * np.exp(panel["dx"].to_numpy())))
    return partial(
        triple_barrier_labels, prices, events, horizon=5, take_profit=0.02, stop_loss=0.02
    )


def _portfolio(size):
    panel = _panel(size, horizon=1)
    keys = ["trade_date", "code"]
    _, day, counts = np.unique(
        panel["trade_date"].to_numpy(), return_inverse=True, return_counts=True
    )
    holdings = panel.select(keys).append_column("weight", pa.array(1.0 / counts[day]))
    risk = panel.select(keys + ["x"]).take(np.arange(size - 1, -1, -1))
    return partial(portfolio_report, holdings, panel, risk_table=risk, transaction_cost_bps=10.0)


def _snapshot(size, *, dtype=np.float32, code_range="low"):
    width = (size + 99) // 100
    day, index = np.divmod(np.arange(size), width)
    codes = index
    if code_range == "high":
        codes = index + 600000
    elif code_range == "mixed":
        codes = np.where(index < width // 2, index, index + 600000)
    keys = pa.table({"trade_date": _dates(day), "code": codes.astype(dtype)})
    weights = (index + day) % width + 1.0
    holdings = keys.append_column("weight", pa.array(weights / np.bincount(day, weights)[day]))
    returns = keys.append_column("label_end_date", _dates(day + 1))
    returns = returns.append_column("dx", pa.array(np.log1p(((index + day) % 7 - 3) * 0.001)))

    def shuffle(table, seed):
        shuffled = table.take(np.random.default_rng(seed).permutation(size))
        return pa.Table.from_batches(shuffled.to_batches(max_chunksize=1000))

    return partial(
        portfolio_report, shuffle(holdings, 42), shuffle(returns, 695), transaction_cost_bps=10.0
    )


def _reports(size):
    rng = np.random.default_rng(42)
    day = np.arange(size)
    schedule = pa.table({"trade_date": _dates(day), "period_end": _dates(day + 1)})
    return {
        f"strategy_{i}": schedule.append_column(
            "net_return", pa.array(rng.normal(scale=0.01, size=size))
        )
        for i in range(8)
    }


# Tiny smoke runs still need enough observations for mature folds and nonzero variance.
MIN_ROWS = {
    "research_walk_forward": 16,
    "research_cpcv": 16,
    "research_importance": 16,
    "research_selection": 8,
    "research_hrp": 2,
}

WORKLOADS = {
    "research_membership": _membership,
    "research_uniqueness": lambda size: partial(sample_uniqueness, _panel(size)),
    "research_walk_forward": partial(
        _model_case,
        operation=run_walk_forward,
        trial_id="bench",
        min_train_dates=12,
        test_dates=4,
        sample_weight="uniqueness",
    ),
    "research_cpcv": partial(
        _model_case, operation=run_cpcv, trial_id="bench", n_groups=6, test_groups=2
    ),
    "research_importance": partial(
        _model_case, operation=out_of_sample_importance, min_train_dates=12, test_dates=4, seed=42
    ),
    "research_barriers": _barriers,
    "research_portfolio": _portfolio,
    "research_snapshot_float32": _snapshot,
    "research_snapshot_float32_mixed": partial(_snapshot, code_range="mixed"),
    "research_snapshot_float32_high": partial(_snapshot, code_range="high"),
    "research_snapshot_int64": partial(_snapshot, dtype=np.int64),
    "research_selection": lambda size: partial(
        probability_of_backtest_overfitting, _reports(size), n_blocks=8
    ),
    "research_hrp": lambda size: partial(hierarchical_risk_parity, _reports(size)),
}

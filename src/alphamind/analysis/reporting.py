"""Decision-dated, cost-aware accounting for completed non-overlapping periods."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.analysis.calculators import calculate_turn_over
from alphamind.analysis.perfanalysis import aggregate_attribution
from alphamind.analysis.riskanalysis import risk_analysis
from alphamind.data.arrow import (
    as_arrow,
    column_values,
    to_numpy,
    validate_unique_keys,
    with_column,
)
from alphamind.model.validation import _count, _time

_KEYS = ["trade_date", "code"]
_DATE = pa.timestamp("us", tz="UTC")


def _schedule(schedule, days):
    table = as_arrow(schedule).sort_by("trade_date")
    validate_unique_keys(table, ["trade_date"], "Schedule")
    if not table.num_rows or not table["trade_date"].equals(days):
        raise ValueError("Schedule must match decision dates exactly")
    ends = pc.cast(table["period_end"], _DATE)
    dates = table["trade_date"]
    if ends.null_count or pc.any(pc.less_equal(ends, dates)).as_py():
        raise ValueError("period_end must be after trade_date")
    previous = ends.slice(0, len(ends) - 1)
    if "period_start" in table.column_names:
        starts = pc.cast(table["period_start"], _DATE)
        if (
            starts.null_count
            or pc.any(pc.or_(pc.less_equal(starts, dates), pc.greater(starts, ends))).as_py()
        ):
            raise ValueError("period_start must follow trade_date and be no later than period_end")
        if pc.any(pc.greater_equal(previous, starts.slice(1))).as_py():
            raise ValueError("Cannot compound overlapping return windows")
        return pa.table({"trade_date": dates, "period_start": starts, "period_end": ends})
    if pc.any(pc.greater(previous, dates.slice(1))).as_py():
        raise ValueError("Cannot compound overlapping return windows")
    return pa.table({"trade_date": dates, "period_end": ends})


def _ledger(schedule, gross, turnover, leverage, bps, benchmark=None, *, charged=None):
    rate = float(bps) / 10000
    if rate < 0 or not np.isfinite(rate) or np.any(turnover < 0) or np.any(leverage < 0):
        raise ValueError("Costs, turnover and gross leverage must be finite and nonnegative")
    cost = turnover * rate if charged is None else charged
    if np.any(cost < 0) or not np.isfinite(cost).all():
        raise ValueError("Trading fees must be finite and nonnegative")
    net = gross - cost
    nav = np.cumprod(1.0 + net)
    if not np.isfinite([nav, net, leverage]).all() or (nav <= 0).any():
        raise ValueError("Portfolio NAV must remain finite and positive")
    columns = {
        "gross_return": gross,
        "turn_over": turnover,
        "transaction_cost": cost,
        "net_return": net,
        "log_return": np.log1p(net),
        "nav": nav,
        "leverage": leverage,
    }
    if benchmark is not None:
        columns.update(benchmark_return=benchmark, excess_return=net - leverage * benchmark)
    for name, values in columns.items():
        schedule = schedule.append_column(name, pa.array(values))
    return schedule


def return_report(
    performance, *, source, transaction_cost_bps=0.0, schedule=None, diagnostics=None
):
    """Adapt ranked or SQL log returns, or retain already-net intraday returns."""
    table = as_arrow(performance)
    if diagnostics is not None and source != "strategy":
        raise ValueError("Only strategy reports support rebalance diagnostics")
    if source == "intraday":
        if transaction_cost_bps:
            raise ValueError("Intraday returns already include fees")
        validate_unique_keys(table, ["timestamp"], "Intraday")
        table = table.sort_by("timestamp")
        net = column_values(table, "return")
        nav = column_values(table, "nav")
        if (
            not np.isfinite(nav).all()
            or (nav <= 0).any()
            or not np.allclose(np.cumprod(1.0 + net), nav, rtol=1e-9, atol=1e-12)
        ):
            raise ValueError("Intraday NAV does not match net returns")
        return table.rename_columns(
            ["net_return" if name == "return" else name for name in table.column_names]
        ).append_column("log_return", pa.array(np.log1p(net)))
    table = table.sort_by("trade_date")
    validate_unique_keys(table, ["trade_date"], "Performance")
    if source == "rank":
        gross = np.expm1(column_values(table, "return"))
        charged = None
        cost_fields = {"gross_return", "transaction_cost"}
        if cost_fields.intersection(table.column_names):
            if not cost_fields.issubset(table.column_names):
                raise ValueError("Rank reports require gross_return and transaction_cost together")
            if transaction_cost_bps:
                raise ValueError("Rank returns already include fees")
            charged = column_values(table, "transaction_cost")
            reported_net = gross
            gross = np.expm1(column_values(table, "gross_return"))
            if not np.allclose(gross - charged, reported_net, rtol=1e-10, atol=1e-12):
                raise ValueError("Rank fees do not reconcile to the reported net return")
        return _ledger(
            _schedule(table, table["trade_date"]),
            gross,
            column_values(table, "turn_over"),
            np.ones(table.num_rows),
            transaction_cost_bps,
            charged=charged,
        )
    if source != "strategy" or schedule is None:
        raise ValueError("Use rank, intraday or strategy with a realized schedule")
    if table.num_rows < 2 or any(
        table[name][0].as_py() != 0 for name in ("returns", "turn_over", "leverage")
    ):
        raise ValueError("Expected the initial zero row in strategy performance")
    windows = _schedule(schedule, table["trade_date"].slice(0, table.num_rows - 1))
    realized = table.slice(1)
    if diagnostics is not None:
        details = as_arrow(diagnostics).sort_by("trade_date")
        validate_unique_keys(details, ["trade_date"], "Strategy diagnostics")
        if not details["trade_date"].equals(windows["trade_date"]) or not details[
            "turn_over"
        ].equals(realized["turn_over"]):
            raise ValueError("Strategy diagnostics must match decision dates and turnover")
        for name in details.column_names:
            if name not in ("trade_date", "turn_over"):
                windows = windows.append_column(name, details[name])
    return _ledger(
        windows,
        np.expm1(column_values(realized, "returns")),
        column_values(realized, "turn_over"),
        column_values(realized, "leverage"),
        transaction_cost_bps,
        np.expm1(column_values(realized, "benchmark_returns")),
    )


def portfolio_report(
    positions, returns=None, *, transaction_cost_bps=0.0, schedule=None, risk_table=None
):
    """Reconcile executed weight snapshots against security log returns and optional risks."""
    positions = as_arrow(positions)
    returns = positions if returns is None else as_arrow(returns)
    validate_unique_keys(positions, _KEYS, "Holdings")
    validate_unique_keys(returns, _KEYS, "Returns")
    fields = ["dx"] + [k for k in ("label_start", "label_end_date") if k in returns.column_names]
    if "label_start" in fields:
        returns = with_column(returns, "label_start", _time(returns, "label_start"))
    rows = positions.select(_KEYS + ["weight"]).join(
        returns.select(_KEYS + fields), keys=_KEYS, join_type="left outer"
    )
    rows = rows.sort_by([("trade_date", "ascending"), ("code", "ascending")])
    weights = column_values(rows, "weight").astype(float)
    if not len(weights) or not np.isfinite(weights).all():
        raise ValueError("Holdings must contain finite weights")
    held = weights != 0
    log_returns = column_values(rows, "dx").astype(float)
    values = np.expm1(np.where(np.isfinite(log_returns), log_returns, np.nan))
    invalid = np.flatnonzero(held & ~np.isfinite(values))
    if invalid.size:
        raise ValueError(
            f"Missing return for {rows.select(_KEYS).slice(int(invalid[0]), 1).to_pylist()[0]}"
        )
    contributions = np.where(held, values, 0.0) * weights
    rows = rows.append_column("contribution", pa.array(contributions))
    _, offsets = np.unique(column_values(rows, "trade_date"), return_index=True)
    dates = rows["trade_date"].take(pa.array(offsets))
    if schedule is None:
        if "label_end_date" not in fields:
            raise ValueError("Provide a schedule or label_end_date")
        # Only use unheld ends for dates fully in cash.
        by_date = rows.select(["trade_date", "label_end_date"]).append_column(
            "held_end", pc.if_else(held, rows["label_end_date"], None)
        )
        ends = by_date.group_by("trade_date").aggregate(
            [("held_end", "max"), ("label_end_date", "max")]
        )
        schedule = pa.table(
            {
                "trade_date": ends["trade_date"],
                "period_end": pc.coalesce(ends["held_end_max"], ends["label_end_date_max"]),
            }
        )
    windows = _schedule(schedule, dates)
    for label, field in (("label_start", "period_start"), ("label_end_date", "period_end")):
        if label not in fields or field not in windows.column_names:
            continue
        expected = pc.take(windows[field], pc.index_in(rows["trade_date"], value_set=dates))
        matches = pc.fill_null(pc.equal(expected, rows[label]), False)
        if risk_table is None:
            matches = pc.or_(matches, ~held)
        if not pc.all(matches).as_py():
            raise ValueError(f"Held and regression {label} values must match {field}")
    turnover = calculate_turn_over(rows.select(_KEYS + ["weight"]))
    performance = _ledger(
        windows,
        np.add.reduceat(contributions, offsets),
        column_values(turnover, "weight"),
        np.add.reduceat(np.abs(weights), offsets),
        transaction_cost_bps,
    )
    result = {"performance": performance, "positions": rows}
    if risk_table is None:
        return result
    risks = as_arrow(risk_table)
    validate_unique_keys(risks, _KEYS, "Risks")
    factors = [c for c in risks.column_names if c not in _KEYS]
    if not factors or set(factors) & {"fees", "idiosyncratic"}:
        raise ValueError("Provide named risk columns distinct from attribution components")
    if not np.isfinite(values).all():
        raise ValueError("Risk estimation requires returns on the complete regression universe")
    risks = rows.select(_KEYS).join(risks, keys=_KEYS, join_type="inner")
    if not np.isfinite(to_numpy(risks, factors, dtype=float)).all():
        raise ValueError("Risk exposures must be finite")
    security, exposures, coefficients = risk_analysis(
        rows.select(_KEYS + ["weight"]),
        rows.select(_KEYS).append_column("return", pa.array(values)),
        risks,
        return_factor_returns=True,
    )
    attribution = aggregate_attribution(security).append_column(
        "fees", pc.negate(performance["transaction_cost"])
    )
    total = to_numpy(attribution, ["idiosyncratic"] + factors + ["fees"]).sum(axis=1)
    if not np.allclose(total, column_values(performance, "net_return"), rtol=1e-9, atol=1e-12):
        raise ValueError("Attribution does not reconcile to net returns")
    result.update(
        security=security, exposures=exposures, factor_returns=coefficients, attribution=attribution
    )
    return result


def replay_predictions(predictions, *, top_n, transaction_cost_bps=0.0):
    """Replay complete paths with equal weights, ranking before observing returns."""
    top_n = _count(top_n, "top_n")
    table = as_arrow(predictions)
    ids = [name for name in ("trial_id", "path_id") if name in table.column_names]
    validate_unique_keys(table, ids + _KEYS, "Predictions")
    if not table.num_rows:
        raise ValueError("Ranking requires predictions")
    order = [(name, "ascending") for name in ids + ["trade_date"]]
    table = table.sort_by(order + [("prediction", "descending"), ("code", "ascending")])
    breaks = np.zeros(table.num_rows - 1, dtype=bool)
    for name in ids:
        column = column_values(table, name)
        breaks |= column[1:] != column[:-1]
    pieces = {"performance": [], "positions": []}
    for indices in np.split(np.arange(table.num_rows), np.flatnonzero(breaks) + 1):
        path = table.slice(int(indices[0]), len(indices))
        dates = pc.unique(path["trade_date"])
        candidates = path.filter(pc.is_finite(path["prediction"]))
        _, eligible = np.unique(column_values(candidates, "trade_date"), return_counts=True)
        if len(eligible) != len(dates) or np.any(eligible < top_n):
            raise ValueError("Fewer than top_n finite scores on a decision date")
        first = np.cumsum(eligible) - eligible
        selected = np.arange(len(candidates)) - np.repeat(first, eligible) < top_n
        holdings = candidates.filter(pa.array(selected)).append_column(
            "weight", pa.repeat(1.0 / top_n, len(eligible) * top_n)
        )
        report = portfolio_report(holdings, transaction_cost_bps=transaction_cost_bps)
        for name, rows in report.items():
            for key in ids:
                rows = rows.append_column(key, pa.repeat(path[key][0], rows.num_rows))
            pieces[name].append(rows)
    return {name: pa.concat_tables(rows) for name, rows in pieces.items()}

"""Long-only allocations across aligned strategy return streams."""

import numpy as np
import pyarrow as pa
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from alphamind.analysis.reporting import _ledger
from alphamind.analysis.selection import _return_matrix
from alphamind.model.validation import _count
from alphamind.portfolio.meanvariancebuilder import mean_variance_builder


def _covariance(x):
    if len(x) < 2 or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Allocation requires positive variance for each strategy")
    return np.cov(x, rowvar=False)


def _inverse_variance(cov):
    w = 1.0 / np.diag(cov)
    return w / w.sum()


def _hrp(cov):
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    distances = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))
    order = leaves_list(linkage(squareform(distances, checks=False), method="single"))
    weights = np.ones(len(order))

    def variance(group):
        block = cov[np.ix_(group, group)]
        w = _inverse_variance(block)
        return w @ block @ w

    def allocate(indices):
        if len(indices) < 2:
            return
        mid = len(indices) // 2
        a, b = indices[:mid], indices[mid:]
        va, vb = variance(a), variance(b)
        if va + vb <= 0:
            raise ValueError("Cannot allocate between two zero variance clusters")
        weights[a] *= vb / (va + vb)
        weights[b] *= va / (va + vb)
        allocate(a)
        allocate(b)

    allocate(order)
    return weights


def hierarchical_risk_parity(reports):
    """Estimate HRP using only the input estimation window, sorted by strategy name."""
    _, names, matrix = _return_matrix(reports)
    return pa.table({"strategy": names, "weight": _hrp(_covariance(matrix))})


def _minimum_variance(cov):
    n = len(cov)
    risk = dict(cov=cov / np.trace(cov), idsync=None, factor_cov=None, factor_loading=None)
    status, _, weights = mean_variance_builder(
        np.zeros(n), risk, np.zeros(n), 0.0, 1.0, np.ones((n, 1)), (np.ones(1), np.ones(1))
    )
    if np.min(weights) < -1e-6 or abs(weights.sum() - 1) > 1e-6:
        raise ValueError("Minimum variance solution violates long-only budget")
    weights = np.maximum(weights, 0.0)
    return status, weights / weights.sum()


def rolling_allocations(reports, *, lookback, transaction_cost_bps=0.0, include_same_day=False):
    """Apply four allocations to unseen periods and charge incremental allocation costs."""
    lookback = _count(lookback, "lookback", 2)
    schedule, names, matrix = _return_matrix(reports)
    side = "right" if include_same_day else "left"
    cutoffs = np.searchsorted(
        schedule["period_end"].to_numpy(), schedule["trade_date"].to_numpy(), side=side
    )
    first = int(np.searchsorted(cutoffs, lookback))
    if first == len(schedule):
        raise ValueError("lookback leaves no test periods")
    windows = schedule.slice(first)
    n = len(names)
    performance, positions = [], []
    for method in ("equal", "inverse_variance", "hrp", "minimum_variance"):
        allocations = []
        for i, end in enumerate(cutoffs[first:]):
            cov = _covariance(matrix[end - lookback : end])
            status = "computed"
            if method == "equal":
                w = np.full(n, 1.0 / n)
            elif method == "inverse_variance":
                w = _inverse_variance(cov)
            elif method == "hrp":
                w = _hrp(cov)
            else:
                status, w = _minimum_variance(cov)
            allocations.append(w)
            risk = w * (cov @ w)
            shares = (
                risk / risk.sum()
                if risk.sum() > 1.0e-14 * np.trace(cov)
                else pa.nulls(n, pa.float64())
            )
            positions.append(
                pa.table(
                    dict(
                        method=[method] * n,
                        trade_date=pa.repeat(windows["trade_date"][i], n),
                        estimation_end=pa.repeat(schedule["period_end"][int(end) - 1], n),
                        strategy=names,
                        weight=w,
                        risk_share=shares,
                        status=[status] * n,
                    )
                )
            )
        weights = np.stack(allocations)
        turnover = np.abs(np.diff(weights, axis=0, prepend=np.zeros((1, n)))).sum(axis=1)
        ledger = _ledger(
            windows,
            (weights * matrix[first:]).sum(axis=1),
            turnover,
            weights.sum(axis=1),
            transaction_cost_bps,
        )
        ledger = ledger.append_column("method", pa.repeat(method, len(windows)))
        performance.append(
            ledger.append_column("concentration", pa.array((weights**2).sum(axis=1)))
        )
    return dict(performance=pa.concat_tables(performance), positions=pa.concat_tables(positions))

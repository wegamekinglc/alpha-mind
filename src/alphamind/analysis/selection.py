"""Selection diagnostics on common, non-overlapping strategy return periods."""

from itertools import combinations

import numpy as np
import pyarrow as pa
from scipy.stats import kurtosis, norm, rankdata, skew

from alphamind.analysis.reporting import _schedule
from alphamind.data.arrow import as_arrow, column_values
from alphamind.model.validation import _count


def _return_matrix(reports):
    if len(reports) < 2 or not all(isinstance(name, str) and name for name in reports):
        raise ValueError("Supply at least two named strategies")
    names = sorted(reports)
    schedule = None
    columns = []
    for name in names:
        table = as_arrow(reports[name]).sort_by("trade_date")
        windows = _schedule(table, table["trade_date"])
        if schedule is not None and not windows.equals(schedule):
            raise ValueError("Strategies must cover identical periods")
        schedule = windows
        values = column_values(table, "net_return").astype(float)
        if not np.isfinite(values).all() or np.any(values <= -1):
            raise ValueError("Expected finite simple net returns above -1")
        columns.append(values)
    return schedule, names, np.column_stack(columns)


def _sharpe(x):
    if len(x) < 2 or not np.isfinite(x).all() or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Sharpe requires finite returns with positive variance")
    return x.mean(axis=0) / x.std(axis=0, ddof=1)


def probabilistic_sharpe_ratio(returns, *, benchmark=0.0):
    """PSR for an unannualized Sharpe and a benchmark at the same frequency."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(benchmark):
        raise ValueError("PSR requires a finite benchmark and at least three returns")
    sr = _sharpe(x)
    variance = 1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) * sr**2 / 4
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Invalid Sharpe variance estimate")
    return float(norm.cdf((sr - benchmark) * np.sqrt((len(x) - 1) / variance)))


def _hurdle(trial_sharpes, effective_trials):
    scores = np.asarray(trial_sharpes, dtype=float)
    n = _count(effective_trials, "effective_trials", 2)
    if scores.ndim != 1 or len(scores) < n or not np.isfinite(scores).all():
        raise ValueError("Supply finite trial Sharpes covering effective_trials")
    maximum = (1 - np.euler_gamma) * norm.isf(1 / n) + np.euler_gamma * norm.isf(1 / (np.e * n))
    return float(scores.std(ddof=1) * maximum)


def deflated_sharpe_ratio(returns, trial_sharpes, *, effective_trials):
    """PSR against the expected maximum under a zero-mean search null."""
    return probabilistic_sharpe_ratio(returns, benchmark=_hurdle(trial_sharpes, effective_trials))


def compare_returns(reports, *, effective_trials=None):
    """Compare net performance on a shared calendar, including the initial NAV of one."""
    reports = {name: as_arrow(report) for name, report in reports.items()}
    _, names, matrix = _return_matrix(reports)
    scores = _sharpe(matrix)
    hurdle = None if effective_trials is None else _hurdle(scores, effective_trials)
    rows = []
    for name, sr, x in zip(names, scores, matrix.T):
        nav = np.r_[1.0, np.cumprod(1.0 + x)]
        peaks = np.maximum.accumulate(nav)
        times = np.arange(len(nav))
        duration = times - np.maximum.accumulate(np.where(nav == peaks, times, 0))
        table = reports[name]
        rows.append(
            dict(
                strategy=name,
                periods=len(x),
                total_return=nav[-1] - 1,
                volatility=x.std(ddof=1),
                sharpe=sr,
                max_drawdown=(1.0 - nav / peaks).max(),
                max_underwater_periods=duration.max(),
                return_concentration=np.sum((x / np.abs(x).sum()) ** 2),
                mean_turnover=float(column_values(table, "turn_over").mean())
                if "turn_over" in table.column_names
                else None,
                total_cost=float(column_values(table, "transaction_cost").sum())
                if "transaction_cost" in table.column_names
                else None,
                psr=probabilistic_sharpe_ratio(x),
                effective_trials=effective_trials,
                hurdle=hurdle,
                dsr=None if hurdle is None else probabilistic_sharpe_ratio(x, benchmark=hurdle),
            )
        )
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ("strategy", pa.string()),
                ("periods", pa.int64()),
                *(
                    (n, pa.float64())
                    for n in ("total_return", "volatility", "sharpe", "max_drawdown")
                ),
                ("max_underwater_periods", pa.int64()),
                *(
                    (n, pa.float64())
                    for n in ("return_concentration", "mean_turnover", "total_cost", "psr")
                ),
                ("effective_trials", pa.int64()),
                ("hurdle", pa.float64()),
                ("dsr", pa.float64()),
            ]
        ),
    )


def probability_of_backtest_overfitting(reports, *, n_blocks=8):
    """CSCV with contiguous blocks, alphabetical tie breaking and mean test ranks."""
    _, names, matrix = _return_matrix(reports)
    n = _count(n_blocks, "n_blocks", 2)
    if n % 2 or len(matrix) < max(n, 4):
        raise ValueError("n_blocks must be even and fit at least four return periods")
    blocks = np.array_split(np.arange(len(matrix)), n)
    results = []
    for selected in combinations(range(n), n // 2):
        train = np.zeros(len(matrix), dtype=bool)
        train[np.concatenate([blocks[i] for i in selected])] = True
        inside, outside = _sharpe(matrix[train]), _sharpe(matrix[~train])
        winner = int(inside.argmax())
        quantile = rankdata(outside)[winner] / (len(names) + 1)
        results.append(
            dict(
                train_blocks=list(selected),
                winner=names[winner],
                train_sharpe=inside[winner],
                test_sharpe=outside[winner],
                quantile=quantile,
                logit=np.log(quantile / (1.0 - quantile)),
            )
        )
    splits = pa.Table.from_pylist(results)
    return dict(pbo=float(np.mean(column_values(splits, "logit") <= 0)), splits=splits)

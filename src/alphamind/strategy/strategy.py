import copy
from collections import deque
from inspect import signature
from math import isfinite
from numbers import Real
from typing import Literal, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.analysis.factoranalysis import _er_portfolio_analysis, er_portfolio_analysis
from alphamind.data.arrow import (
    align_values,
    as_arrow,
    as_arrow_array,
    column_values,
    timestamp_scalar,
    to_numpy,
    validate_unique_keys,
    with_column,
)
from alphamind.data.calendar import advanceDateByCalendar, makeSchedule
from alphamind.data.engines.sqlengine import SqlEngine, industry_styles, macro_styles, risk_styles
from alphamind.data.processing import factor_processing
from alphamind.exceptions.exceptions import PortfolioBuilderException
from alphamind.execution.naiveexecutor import NaiveExecutor
from alphamind.execution.pipeline import ExecutionPipeline
from alphamind.model.composer import train_model
from alphamind.portfolio.constraints import LinearConstraints
from alphamind.portfolio.linearbuilder import _SUCCESS_STATUSES, _solve_linear
from alphamind.utilities import alpha_logger, map_freq

all_styles = risk_styles + industry_styles + macro_styles

_TOLERANCE = 1e-6
_DIAGNOSTICS_SCHEMA = pa.schema(
    [
        pa.field("trade_date", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("initial_status", pa.string(), nullable=False),
        pa.field("final_status", pa.string(), nullable=False),
        pa.field("turn_over_limit", pa.float64()),
        pa.field("turn_over_applied", pa.bool_(), nullable=False),
        pa.field("retried", pa.bool_(), nullable=False),
        pa.field("turn_over_relaxed", pa.bool_(), nullable=False),
        pa.field("turn_over", pa.float64(), nullable=False),
        pa.field("exit_turn_over", pa.float64(), nullable=False),
        pa.field("turn_over_precheck_failed", pa.bool_(), nullable=False),
    ]
)


def _fetch_returns(fetch, *args, **kwargs):
    # An older data provider may supply returns without a known realization date.
    try:
        signature(fetch).bind(*args, include_label_end_date=True, **kwargs)
    except (TypeError, ValueError):
        pass
    else:
        kwargs["include_label_end_date"] = True
    rows = as_arrow(fetch(*args, **kwargs))
    if pa.types.is_null(rows["dx"].type):
        rows = with_column(rows, "dx", pc.cast(rows["dx"], pa.float64()))
    if "label_end_date" not in rows.column_names:
        rows = rows.append_column(
            "label_end_date", pa.nulls(rows.num_rows, type=pa.timestamp("us", tz="UTC"))
        )
    return rows


def _backtest_rows(factors, industries, benchmark, risk, returns):
    keys = ["trade_date", "code"]
    validate_unique_keys(returns, keys, "Forward returns")
    validated = returns.select(keys)
    if all(t.select(keys).equals(validated) for t in (factors, industries, benchmark, risk)):
        # The same unique, non-null keys in the same order make all four joins redundant.
        tables = [factors] + [t.drop(keys) for t in (industries, benchmark, risk, returns)]
        return pa.Table.from_arrays(
            [column for t in tables for column in t.columns],
            names=[name for t in tables for name in t.column_names],
        )
    rows = factors.join(industries, keys=keys, join_type="inner")
    rows = rows.join(benchmark, keys=keys, join_type="left outer")
    rows = rows.join(risk, keys=keys, join_type="inner")
    validate_unique_keys(rows, keys, "Decision data")
    return rows.join(returns, keys=keys, join_type="left outer")


def _daily_prices(data):
    # Prepared data is sorted. Preserve within-day order for caller-supplied panels too.
    runs = pc.run_end_encode(as_arrow_array(data["trade_date"]))
    if pc.any(pc.greater(runs.values[:-1], runs.values[1:])).as_py():
        data = data.sort_by("trade_date")
        runs = pc.run_end_encode(as_arrow_array(data["trade_date"]))
    start = 0
    for day, stop in zip(runs.values.to_pylist(), runs.run_ends.to_pylist()):
        yield day, data.slice(start, stop - start)
        start = stop


def _rebalance_error(day, status, initial_status, solver_status):
    return PortfolioBuilderException(
        f"Portfolio construction on {day.date()} failed with {status}",
        status=status,
        trade_date=day,
        initial_status=initial_status,
        solver_status=solver_status,
    )


def _within_bounds(values, lower, upper):
    return (
        np.isfinite(values).all()
        and np.all(values >= lower - _TOLERANCE)
        and np.all(values <= upper + _TOLERANCE)
    )


def _bound_values(codes, bounds, default):
    code_array = as_arrow_array(codes)
    names = [name for name in bounds if name != "other"]
    keys = pa.array(names, type=code_array.type)
    values = pa.array([bounds[name] for name in names], type=pa.float64())
    aligned = align_values(code_array, keys, values, default=bounds.get("other", default))
    return aligned.to_numpy(zero_copy_only=False)


class RunningSetting:
    def __init__(
        self,
        lbound=None,
        ubound=None,
        weights_bandwidth=None,
        rebalance_method="risk_neutral",
        bounds=None,
        *,
        on_infeasible: Optional[Literal["raise", "relax_turnover"]] = None,
        **kwargs,
    ):
        if on_infeasible not in (None, "raise", "relax_turnover"):
            raise ValueError(f"Unknown on_infeasible policy: {on_infeasible!r}")
        limit = kwargs.get("turn_over_target")
        if on_infeasible is not None and limit is not None:
            message = "turn_over_target must be a nonnegative finite real or None"
            if isinstance(limit, bool) or not isinstance(limit, Real) or limit < 0:
                raise ValueError(message)
            try:
                limit = float(limit)
            except OverflowError as exc:
                raise ValueError(message) from exc
            if not isfinite(limit):
                raise ValueError(message)
            kwargs["turn_over_target"] = limit
        self.on_infeasible = on_infeasible
        self.lbound = lbound
        self.ubound = ubound
        self.weights_bandwidth = weights_bandwidth
        self.executor = NaiveExecutor()
        self.rebalance_method = rebalance_method
        self.bounds = {} if on_infeasible is not None and bounds is None else bounds
        self.more_opts = kwargs


class Strategy:
    def __init__(
        self,
        alpha_model,
        data_meta,
        universe,
        start_date,
        end_date,
        freq,
        benchmark=905,
        industry_cat="sw_adj",
        industry_level=1,
        dask_client=None,
    ):
        self.alpha_model = alpha_model
        self.data_meta = data_meta
        self.universe = universe
        self.benchmark = benchmark
        self.dates = [
            value.strftime("%Y-%m-%d")
            for value in makeSchedule(start_date, end_date, freq, "china.sse")
        ]
        self.industry_cat = industry_cat
        self.industry_level = industry_level
        self.freq = freq
        self.horizon = map_freq(freq)
        self.engine = SqlEngine(self.data_meta.data_source)
        self.dask_client = dask_client
        self.total_data = None
        self.index_return = None
        self.risk_models = None
        self.alpha_models = None

    def prepare_backtest_data(self):
        factors = self.engine.fetch_factor_range(
            self.universe, self.alpha_model.formulas, dates=self.dates
        )
        industries = self.engine.fetch_industry_matrix_range(
            self.universe, dates=self.dates, category=self.industry_cat, level=self.industry_level
        )
        benchmark = self.engine.fetch_benchmark_range(dates=self.dates, benchmark=self.benchmark)
        self.risk_models, _, risk_exposure = self.engine.fetch_risk_model_range(
            self.universe,
            dates=self.dates,
            risk_model=self.data_meta.risk_model,
            model_type="factor",
        )
        returns = _fetch_returns(
            self.engine.fetch_dx_return_range,
            self.universe,
            dates=self.dates,
            horizon=self.horizon,
            offset=1,
        )
        total_data = _backtest_rows(factors, industries, benchmark, risk_exposure, returns)
        weight_index = total_data.schema.get_field_index("weight")
        total_data = total_data.set_column(
            weight_index, "weight", pc.fill_null(total_data["weight"], 0.0)
        )
        total_data = total_data.append_column(
            "benchmark", pc.cast(pc.greater(total_data["weight"], 0.0), pa.float64())
        )
        total_data = total_data.append_column(
            "total", pa.repeat(pa.scalar(1.0, type=pa.float64()), total_data.num_rows)
        )
        self.total_data = total_data.sort_by([("trade_date", "ascending"), ("code", "ascending")])
        self.index_return = self.engine.fetch_dx_return_index_range(
            self.benchmark, dates=self.dates, horizon=self.horizon, offset=1
        )

    def prepare_backtest_models(self):
        if self.total_data is None:
            self.prepare_backtest_data()
        dates = sorted(pc.unique(self.total_data["trade_date"]).to_pylist())
        if self.dask_client is None:
            self.alpha_models = {
                ref_date: train_model(
                    ref_date.strftime("%Y-%m-%d"), self.alpha_model, self.data_meta
                )[0]
                for ref_date in dates
            }
        else:

            def worker(ref_date):
                return ref_date, train_model(
                    ref_date.strftime("%Y-%m-%d"), self.alpha_model, self.data_meta
                )[0]

            futures = self.dask_client.map(worker, dates)
            self.alpha_models = dict(self.dask_client.gather(futures))
        alpha_logger.info("alpha models training finished ...")

    def _settle(self, day, executed, prices):
        """Match this decision's actual holdings to returns, including retained exits."""
        codes = executed["code"]
        if codes.null_count or len(pc.unique(codes)) != len(codes):
            validate_unique_keys(executed, ["code"], f"Holdings on {day.date()}")
        weights = column_values(executed, "weight")
        held = weights != 0.0
        if codes.equals(prices["code"]):
            benchmark, dx, ends = prices["weight"], prices["dx"], prices["label_end_date"]
        else:
            indices = pc.index_in(codes, value_set=prices["code"])
            benchmark = pc.take(prices["weight"], indices)
            outside = pc.and_(pc.is_null(indices), pa.array(held))
            fetch = getattr(self.engine, "fetch_dx_return", None)
            if pc.any(outside).as_py() and fetch is not None:
                extra = _fetch_returns(
                    fetch,
                    day.strftime("%Y-%m-%d"),
                    codes.filter(outside).to_pylist(),
                    horizon=self.horizon,
                    offset=1,
                )
                validate_unique_keys(extra, ["code"], "Retained returns")
                fields = ["code", "dx", "label_end_date"]
                prices = pa.concat_tables(
                    [prices.select(fields), extra.select(fields)], promote_options="permissive"
                )
                indices = pc.index_in(codes, value_set=prices["code"])
            dx = pc.take(prices["dx"], indices)
            ends = pc.take(prices["label_end_date"], indices)
        realized = dx.to_numpy(zero_copy_only=False)
        invalid = np.flatnonzero(held & ~np.isfinite(realized))
        if invalid.size:
            code = codes[int(invalid[0])].as_py()
            raise ValueError(f"Missing or invalid return on {day.date()} for held code {code!r}")
        if not held.all():
            ends = ends.filter(pa.array(held))
        if pc.any(pc.less_equal(ends, day)).as_py():
            raise ValueError(f"Invalid return window end on {day.date()}")
        # An all-cash portfolio has a known zero return at the decision.
        end = pc.max(ends, skip_nulls=False).as_py() if len(ends) else day
        performance = weights[held] @ np.expm1(realized[held])
        snapshot = executed.append_column("benchmark_weight", benchmark).append_column("dx", dx)
        return snapshot, performance, end

    @staticmethod
    def _create_lu_bounds(running_setting, codes, benchmark_w):
        lbound = np.zeros_like(benchmark_w)
        ubound = np.ones_like(benchmark_w)
        if running_setting.weights_bandwidth is not None:
            lbound = np.maximum(0.0, benchmark_w - running_setting.weights_bandwidth)
            ubound = running_setting.weights_bandwidth + benchmark_w
        lb = running_setting.lbound
        ub = running_setting.ubound
        if lb is not None:
            if not isinstance(lb, dict):
                lbound = np.ones_like(benchmark_w) * lb
            else:
                lbound = _bound_values(codes, lb, 0.0)
        if ub is not None:
            if not isinstance(ub, dict):
                ubound = np.ones_like(benchmark_w) * ub
            else:
                ubound = _bound_values(codes, ub, 1.0)
        return lbound, ubound

    def run(self, running_setting, *, return_diagnostics=False):
        """Execute rebalances and optionally append a table of per-decision solver diagnostics."""
        policy = running_setting.on_infeasible
        report_rebalance = policy is not None or return_diagnostics
        if report_rebalance and (
            running_setting.rebalance_method != "risk_neutral"
            or type(running_setting.executor) is not NaiveExecutor
            or running_setting.executor.current_pos is not None
        ):
            raise ValueError(
                "Explicit turnover policies and diagnostics require risk_neutral and an unseeded NaiveExecutor"
            )
        limit = running_setting.more_opts.get("turn_over_target")
        diagnostics = []
        if self.total_data is None:
            self.prepare_backtest_data()
        if self.alpha_models is None:
            self.prepare_backtest_models()
        rets, turn_overs, leverages = [], [], []
        previous_pos = None
        executor = copy.deepcopy(running_setting.executor)
        positions = []
        pending = deque()
        missing_end = False
        dates = []
        for ref_date, prices in _daily_prices(self.total_data):
            dates.append(ref_date)
            # Release complete windows in decision order, never on their last price date.
            while pending and pending[0][0] is not None and pending[0][0] < ref_date:
                executor.update(data_dict=pending.popleft()[1])
            if "label_end_date" not in prices.column_names:
                prices = prices.append_column(
                    "label_end_date", pa.nulls(prices.num_rows, type=prices["trade_date"].type)
                )
            data = prices.drop(["dx", "label_end_date"])
            model = self.alpha_models[ref_date]
            codes = data["code"]
            if previous_pos is None:
                current_position = None
            elif codes.equals(previous_pos["code"]) and not previous_pos["weight"].null_count:
                current_position = column_values(previous_pos, "weight")
            else:
                current_position = align_values(
                    codes, previous_pos["code"], previous_pos["weight"]
                ).to_numpy(zero_copy_only=False)
            benchmark_w = column_values(data, "weight")
            constraints = LinearConstraints(running_setting.bounds, data, benchmark_w)
            lbound, ubound = self._create_lu_bounds(running_setting, codes, benchmark_w)
            risks = (
                to_numpy(data, self.data_meta.neutralized_risk, dtype=float)
                if self.data_meta.neutralized_risk
                else None
            )
            new_factors = factor_processing(
                to_numpy(data, model.features, dtype=float),
                pre_process=self.data_meta.pre_process,
                risk_factors=risks,
                post_process=self.data_meta.post_process,
            )
            factor_table = pa.table(
                {name: new_factors[:, index] for index, name in enumerate(model.features)}
            )
            er = model.predict(factor_table).astype(float)
            rebalance = None
            if report_rebalance:
                exit_turn_over = 0.0
                if previous_pos is not None:
                    exited = previous_pos.filter(
                        pc.invert(pc.is_in(previous_pos["code"], value_set=codes))
                    )
                    exit_turn_over = pc.sum(pc.abs(exited["weight"])).as_py() or 0.0
                rebalance = dict(
                    trade_date=timestamp_scalar(ref_date).as_py(),
                    turn_over_limit=limit,
                    exit_turn_over=exit_turn_over,
                    turn_over_precheck_failed=False,
                    retried=False,
                    turn_over_relaxed=False,
                )
            if policy is None:
                target_pos = self._calculate_pos(
                    running_setting,
                    er,
                    data,
                    constraints,
                    benchmark_w,
                    lbound,
                    ubound,
                    self.risk_models[ref_date].get_risk_profile(codes),
                    current_position,
                    diagnostic=rebalance,
                )
            else:
                target_pos = self._calculate_constrained_pos(
                    policy,
                    er,
                    data,
                    constraints,
                    lbound,
                    ubound,
                    current_position,
                    rebalance,
                )
            target_pos = target_pos.append_column("code", codes)
            trade_date = data["trade_date"]
            if trade_date.type != pa.timestamp("us", tz="UTC"):
                trade_date = pa.repeat(ref_date, target_pos.num_rows)
            target_pos = target_pos.append_column("trade_date", trade_date)
            turn_over, executed_pos = executor.execute(target_pos=target_pos)
            if (
                policy is not None
                and rebalance["turn_over_applied"]
                and not rebalance["turn_over_relaxed"]
                and turn_over > limit + _TOLERANCE
            ):
                raise _rebalance_error(
                    rebalance["trade_date"],
                    "constraint_violation",
                    rebalance["initial_status"],
                    rebalance["final_status"],
                )
            if return_diagnostics:
                diagnostics.append(dict(rebalance, turn_over=turn_over))
            if executed_pos.num_rows != len(trade_date):
                trade_date = pa.repeat(trade_date[0], executed_pos.num_rows)
            executed_pos = with_column(executed_pos, "trade_date", trade_date)
            snapshot, ret, end = self._settle(ref_date, executed_pos, prices)
            if end is None and not missing_end:
                alpha_logger.warning(
                    "Missing label_end_date on %s. Deferring executor return updates until "
                    "all remaining decisions are complete.",
                    ref_date.date(),
                )
                missing_end = True
            leverages.append(float(np.abs(column_values(executed_pos, "weight")).sum()))
            rets.append(np.log1p(ret))
            if not isinstance(executor, ExecutionPipeline):
                executor.set_current(executed_pos)
            pending.append((end, {"return": ret, "leverage": leverages[-1]}))
            turn_overs.append(turn_over)
            positions.append(snapshot)
            previous_pos = executed_pos

        # Complete the executor lifecycle only after all historical decisions are frozen.
        for _, update in pending:
            executor.update(data_dict=update)
        positions = pa.concat_tables(positions, promote_options="permissive")
        next_date = advanceDateByCalendar("china.sse", dates[-1], self.freq)
        output_dates = dates + [next_date]
        benchmark_returns = align_values(
            as_arrow_array(dates),
            self.index_return["trade_date"],
            self.index_return["dx"],
            default=np.nan,
        ).to_numpy(zero_copy_only=False)
        shifted_returns = [0.0] + rets
        shifted_benchmark = np.concatenate(([0.0], benchmark_returns))
        shifted_leverage = [0.0] + leverages
        excess = np.asarray(shifted_returns) - np.asarray(shifted_benchmark) * np.asarray(
            shifted_leverage
        )
        ret_table = pa.table(
            {
                "trade_date": output_dates,
                "returns": shifted_returns,
                "turn_over": [0.0] + turn_overs,
                "leverage": shifted_leverage,
                "benchmark_returns": shifted_benchmark,
                "excess_return": excess,
            }
        )
        if return_diagnostics:
            return (
                ret_table,
                positions,
                pa.Table.from_pylist(diagnostics, schema=_DIAGNOSTICS_SCHEMA),
            )
        return ret_table, positions

    @staticmethod
    def _calculate_constrained_pos(
        policy, er, data, constraints, lbound, ubound, current, diagnostic
    ):
        limit = diagnostic["turn_over_limit"]
        exit_cost = diagnostic["exit_turn_over"]
        applied = current is not None and limit is not None
        precheck_failed = applied and exit_cost > limit + _TOLERANCE
        budget = max(0.0, limit - exit_cost) if applied else None
        exposure = constraints.risk_exp
        targets = constraints.risk_targets()

        def solve(turnover_budget):
            status, _, weights = _solve_linear(
                er, lbound, ubound, exposure, targets, turnover_budget, current
            )
            return status, weights

        if precheck_failed:
            status, weights = "infeasible", None
            solver_status = None
        else:
            status, weights = solve(budget)
            solver_status = status
        initial_status = status
        retry = policy == "relax_turnover" and applied and status == "infeasible"
        if retry:
            status, weights = solve(None)
            solver_status = status
        day = diagnostic["trade_date"]
        if status not in _SUCCESS_STATUSES:
            raise _rebalance_error(day, status, initial_status, solver_status)
        if weights is None or not (
            _within_bounds(weights, lbound, ubound) and _within_bounds(weights @ exposure, *targets)
        ):
            raise _rebalance_error(day, "constraint_violation", initial_status, solver_status)
        diagnostic.update(
            initial_status=initial_status,
            final_status=status,
            turn_over_applied=applied,
            turn_over_precheck_failed=precheck_failed,
            retried=retry,
            turn_over_relaxed=retry,
        )
        return pa.table({"weight": weights, "industry": data["industry_name"], "er": er.flatten()})

    def _calculate_pos(
        self,
        running_setting,
        er,
        data,
        constraints,
        benchmark_w,
        lbound,
        ubound,
        risk_model,
        current_position,
        *,
        diagnostic=None,
    ):
        more_opts = running_setting.more_opts
        options = dict(
            industry=column_values(data, "industry_name"),
            dx_return=None,
            constraints=constraints,
            detail_analysis=False,
            benchmark=benchmark_w,
            method=running_setting.rebalance_method,
            lbound=lbound,
            ubound=ubound,
            target_vol=more_opts.get("target_vol"),
            risk_model=risk_model,
        )
        portfolio = er_portfolio_analysis if diagnostic is None else _er_portfolio_analysis
        limit = more_opts.get("turn_over_target")
        retry = False
        try:
            result = portfolio(
                er, current_position=current_position, turn_over_target=limit, **options
            )
            initial_status = result[2] if diagnostic is not None else None
        except PortfolioBuilderException as exc:
            retry = True
            initial_status = exc.status or str(exc)
            alpha_logger.warning("Not able to fit the constraints. Using full re-balance.")
            try:
                result = portfolio(er, **options)
            except PortfolioBuilderException as retry_error:
                if diagnostic is None:
                    raise
                status = retry_error.status or str(retry_error)
                raise _rebalance_error(
                    diagnostic["trade_date"], status, initial_status, retry_error.solver_status
                ) from retry_error
        if diagnostic is not None:
            applied = current_position is not None and bool(limit)
            diagnostic.update(
                initial_status=initial_status,
                final_status=result[2],
                turn_over_applied=applied,
                retried=retry,
                turn_over_relaxed=retry and applied,
            )
        return result[0]

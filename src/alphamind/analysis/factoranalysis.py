# -*- coding: utf-8 -*-
"""
Created on 2017-5-25

@author: cheng.li
"""

import math
from typing import Optional, Tuple, Union

import numpy as np
import pyarrow as pa

from alphamind.data.arrow import to_numpy
from alphamind.data.processing import factor_processing
from alphamind.data.standardize import standardize
from alphamind.data.winsorize import winsorize_normal
from alphamind.portfolio._eligibility import check_strict_eligibility
from alphamind.portfolio.constraints import Constraints, LinearConstraints
from alphamind.portfolio.linearbuilder import linear_builder
from alphamind.portfolio.longshortbulder import long_short_builder
from alphamind.portfolio.meanvariancebuilder import mean_variance_builder, target_vol_builder
from alphamind.portfolio.rankbuilder import rank_build
from alphamind.settlement.simplesettle import simple_settle


def factor_analysis(
    factors: pa.Table,
    factor_weights: np.ndarray,
    industry: np.ndarray,
    d1returns: np.ndarray = None,
    detail_analysis=True,
    benchmark: Optional[np.ndarray] = None,
    risk_exp: Optional[np.ndarray] = None,
    is_tradable: Optional[np.ndarray] = None,
    constraints: Optional[Constraints] = None,
    method="risk_neutral",
    *,
    strict_eligibility: bool = False,
    **kwargs,
) -> Tuple[pa.Table, Optional[pa.Table]]:
    if "pre_process" in kwargs:
        pre_process = kwargs["pre_process"]
        del kwargs["pre_process"]
    else:
        pre_process = [winsorize_normal, standardize]

    if "post_process" in kwargs:
        post_process = kwargs["post_process"]
        del kwargs["post_process"]
    else:
        post_process = [winsorize_normal, standardize]

    er = (
        factor_processing(to_numpy(factors, dtype=float), pre_process, risk_exp, post_process)
        @ factor_weights
    )

    return er_portfolio_analysis(
        er,
        industry,
        d1returns,
        constraints,
        detail_analysis,
        benchmark,
        is_tradable,
        method,
        strict_eligibility=strict_eligibility,
        **kwargs,
    )


def er_portfolio_analysis(
    er: np.ndarray,
    industry: np.ndarray,
    dx_return: np.ndarray,
    constraints: Optional[Union[LinearConstraints, Constraints]] = None,
    detail_analysis=True,
    benchmark: Optional[np.ndarray] = None,
    is_tradable: Optional[np.ndarray] = None,
    method="risk_neutral",
    *,
    strict_eligibility: bool = False,
    **kwargs,
) -> Tuple[pa.Table, Optional[pa.Table]]:
    target, analysis, _ = _er_portfolio_analysis(
        er,
        industry,
        dx_return,
        constraints,
        detail_analysis,
        benchmark,
        is_tradable,
        method,
        strict_eligibility=strict_eligibility,
        **kwargs,
    )
    return target, analysis


def _er_portfolio_analysis(
    er,
    industry,
    dx_return,
    constraints=None,
    detail_analysis=True,
    benchmark=None,
    is_tradable=None,
    method="risk_neutral",
    *,
    strict_eligibility=False,
    **kwargs,
):
    check_strict_eligibility(strict_eligibility)
    if strict_eligibility:
        if method != "rank" or "groups" in kwargs:
            raise ValueError("strict_eligibility requires method='rank' without groups")
        if "use_rank" not in kwargs:
            raise ValueError("strict_eligibility requires use_rank")
        if er.ndim != 1 and not (er.ndim == 2 and er.shape[1] == 1):
            raise ValueError("rank analysis requires one score per row")
        if np.ma.is_masked(benchmark):
            raise ValueError("benchmark cannot contain missing weights")
        benchmark = np.asarray(benchmark)
        if (
            benchmark.shape != (len(er),)
            or benchmark.dtype.kind not in "iuf"
            or not np.isfinite(benchmark).all()
        ):
            raise ValueError("benchmark must contain one finite weight per row")
    er = er.flatten()

    def create_constraints(benchmark, **kwargs):
        if "lbound" in kwargs:
            lbound = kwargs["lbound"].copy()
            del kwargs["lbound"]
        else:
            lbound = np.maximum(0.0, benchmark - 0.01)

        if "ubound" in kwargs:
            ubound = kwargs["ubound"].copy()
            del kwargs["ubound"]
        else:
            ubound = 0.01 + benchmark
        if is_tradable is not None:
            ubound[~is_tradable] = np.minimum(lbound, ubound)[~is_tradable]

        risk_lbound, risk_ubound = constraints.risk_targets()
        cons_exp = constraints.risk_exp
        return lbound, ubound, cons_exp, risk_lbound, risk_ubound

    status = None
    if method == "risk_neutral":
        lbound, ubound, cons_exp, risk_lbound, risk_ubound = create_constraints(benchmark, **kwargs)

        turn_over_target = kwargs.get("turn_over_target")
        current_position = kwargs.get("current_position")

        status, _, weights = linear_builder(
            er,
            risk_constraints=cons_exp,
            lbound=lbound,
            ubound=ubound,
            risk_target=(risk_lbound, risk_ubound),
            turn_over_target=turn_over_target,
            current_position=current_position,
        )
        if status not in ("optimal", "optimal_inaccurate"):
            raise ValueError("linear programming optimizer in status: {0}".format(status))

    elif method == "rank":
        selected = rank_build(
            er,
            use_rank=kwargs["use_rank"],
            masks=is_tradable,
            strict_eligibility=strict_eligibility,
        ).flatten()
        if strict_eligibility:
            # Accumulate independently of the input's integer or float width.
            try:
                budget = (
                    float(sum(map(int, benchmark)))
                    if benchmark.dtype.kind in "iu"
                    else math.fsum(benchmark)
                )
            except OverflowError as exc:
                raise ValueError("benchmark total must be finite") from exc
            if not math.isfinite(budget):
                raise ValueError("benchmark total must be finite")
        else:
            budget = benchmark.sum()
        weights = selected * budget / kwargs["use_rank"]
    elif method == "ls" or method == "long_short":
        weights = long_short_builder(er).flatten()
    elif method == "mv" or method == "mean_variance":
        lbound, ubound, cons_exp, risk_lbound, risk_ubound = create_constraints(benchmark, **kwargs)
        risk_model = kwargs["risk_model"]

        if "lam" in kwargs:
            lam = kwargs["lam"]
        else:
            lam = 1.0

        status, _, weights = mean_variance_builder(
            er,
            risk_model=risk_model,
            bm=benchmark,
            lbound=lbound,
            ubound=ubound,
            risk_exposure=cons_exp,
            risk_target=(risk_lbound, risk_ubound),
            lam=lam,
        )
        if status != "optimal":
            raise ValueError("mean variance optimizer in status: {0}".format(status))

    elif method == "tv" or method == "target_vol":
        lbound, ubound, cons_exp, risk_lbound, risk_ubound = create_constraints(benchmark, **kwargs)
        risk_model = kwargs["risk_model"]

        if "target_vol" in kwargs:
            target_vol = kwargs["target_vol"]
        else:
            target_vol = 1.0

        status, _, weights = target_vol_builder(
            er,
            risk_model=risk_model,
            bm=benchmark,
            lbound=lbound,
            ubound=ubound,
            risk_exposure=cons_exp,
            risk_target=(risk_lbound, risk_ubound),
            vol_target=target_vol,
        )
    else:
        raise ValueError("Unknown building type ({0})".format(method))

    if detail_analysis:
        analysis = simple_settle(weights, dx_return, industry, benchmark)
    else:
        analysis = None
    return pa.table({"weight": weights, "industry": industry, "er": er}), analysis, status

# -*- coding: utf-8 -*-
"""
Created on 2017-5-5

@author: cheng.li
"""

from typing import Tuple, Union

import numpy as np

from alphamind.exceptions.exceptions import PortfolioBuilderException
from alphamind.portfolio.optimizers import L1LPOptimizer, LPOptimizer

_SUCCESS_STATUSES = ("optimal", "optimal_inaccurate")


def linear_builder(
    er: np.ndarray,
    lbound: Union[np.ndarray, float] = None,
    ubound: Union[np.ndarray, float] = None,
    risk_constraints: np.ndarray = None,
    risk_target: Tuple[np.ndarray, np.ndarray] = None,
    turn_over_target: float = None,
    current_position: np.ndarray = None,
    method: str = "deprecated",
) -> Tuple[str, np.ndarray, np.ndarray]:
    status, objective, weights = _solve_linear(
        er,
        lbound,
        ubound,
        risk_constraints,
        risk_target,
        turn_over_target or None,
        current_position,
    )
    if status not in _SUCCESS_STATUSES:
        raise PortfolioBuilderException(status, status=status, solver_status=status)
    return status, objective, weights


def _solve_linear(
    er, lbound, ubound, risk_constraints, risk_target, turn_over_target, current_position
):
    er = er.flatten()

    if risk_constraints is not None and risk_constraints.shape[1] > 0:
        risk_lbound = risk_target[0].reshape((-1, 1))
        risk_ubound = risk_target[1].reshape((-1, 1))
        cons_matrix = np.concatenate((risk_constraints.T, risk_lbound, risk_ubound), axis=1)
    else:
        cons_matrix = None

    if turn_over_target is None or current_position is None:
        prob = LPOptimizer(-er, cons_matrix, lbound, ubound)
    else:
        prob = L1LPOptimizer(
            objective=-er,
            cons_matrix=cons_matrix,
            current_pos=current_position,
            target_turn_over=turn_over_target,
            lbound=lbound,
            ubound=ubound,
        )
    status = prob.status()
    if status in _SUCCESS_STATUSES:
        return status, prob.feval(), prob.x_value()
    return status, None, None


if __name__ == "__main__":
    n = 5
    lb = np.zeros(n)
    ub = 4.0 / n * np.ones(n)
    er = np.random.randn(n)
    current_pos = np.random.randint(0, n, size=n)
    current_pos = current_pos / current_pos.sum()
    turn_over_target = 0.1

    cons = np.ones((n, 1))
    risk_lbound = np.ones(1)
    risk_ubound = np.ones(1)

    status, fvalue, x_values = linear_builder(
        er, lb, ub, cons, (risk_lbound, risk_ubound), turn_over_target, current_pos, method="ecos"
    )

    print(status)
    print(fvalue)
    print(x_values)
    print(current_pos)

    print(np.abs(x_values - current_pos).sum())

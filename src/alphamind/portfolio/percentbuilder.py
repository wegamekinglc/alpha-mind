# -*- coding: utf-8 -*-
"""
Created on 2017-5-4

@author: cheng.li
"""

from numbers import Real

import numpy as np
from numpy import zeros, zeros_like

from alphamind.portfolio._eligibility import check_strict_eligibility, select_eligible
from alphamind.utilities import groupby, set_value


def percent_build(
    er: np.ndarray,
    percent: float,
    groups: np.ndarray = None,
    masks: np.ndarray = None,
    *,
    strict_eligibility: bool = False,
) -> np.ndarray:
    """Size each quota before filtering, optionally requiring enough eligible finite scores."""
    check_strict_eligibility(strict_eligibility)
    if strict_eligibility:
        if (
            not isinstance(percent, Real)
            or isinstance(percent, (bool, np.timedelta64))
            or not 0 <= percent <= 1
        ):
            raise ValueError("percent must be a finite proportion in [0, 1]")
        # The cross-section size can exceed the range of a NumPy scalar.
        proportion = percent.item() if isinstance(percent, np.generic) else percent
        return select_eligible(er, groups, masks, lambda size: int(proportion * size))

    er = er.copy()

    if masks is not None:
        er[~masks] = -np.inf

    if er.ndim == 1 or (er.shape[0] == 1 or er.shape[1] == 1):
        # fast path methods for single column er
        neg_er = -er.flatten()
        length = len(neg_er)
        weights = zeros((length, 1))
        if groups is not None:
            index_diff, order = groupby(groups)
            start = 0
            for diff_loc in index_diff:
                current_index = order[start : diff_loc + 1]
                current_ordering = neg_er[current_index].argsort()
                current_ordering = np.reshape(current_ordering, (-1, 1))
                use_rank = int(percent * len(current_index))
                set_value(weights, current_index[current_ordering[:use_rank]], 1.0)
                start = diff_loc + 1
        else:
            ordering = neg_er.argsort()
            use_rank = int(percent * len(neg_er))
            weights[ordering[:use_rank]] = 1.0
        return weights.reshape(er.shape)
    else:
        neg_er = -er
        weights = zeros_like(er)

        if groups is not None:
            index_diff, order = groupby(groups)
            start = 0
            for diff_loc in index_diff:
                current_index = order[start : diff_loc + 1]
                current_ordering = neg_er[current_index].argsort(axis=0)
                use_rank = int(percent * len(current_index))
                set_value(weights, current_index[current_ordering[:use_rank]], 1)
                start = diff_loc + 1
        else:
            ordering = neg_er.argsort(axis=0)
            use_rank = int(percent * len(neg_er))
            set_value(weights, ordering[:use_rank], 1.0)
        return weights

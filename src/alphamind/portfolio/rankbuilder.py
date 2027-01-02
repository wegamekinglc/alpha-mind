# -*- coding: utf-8 -*-
"""
Created on 2017-4-26

@author: cheng.li
"""

from numbers import Integral

import numpy as np
from numpy import zeros, zeros_like

from alphamind.portfolio._eligibility import check_strict_eligibility, select_eligible
from alphamind.utilities import groupby, set_value


def rank_build(
    er: np.ndarray,
    use_rank: int,
    groups: np.ndarray = None,
    masks: np.ndarray = None,
    *,
    strict_eligibility: bool = False,
) -> np.ndarray:
    """Select K rows per group and signal, optionally requiring K eligible finite scores."""
    check_strict_eligibility(strict_eligibility)
    if strict_eligibility:
        if (
            not isinstance(use_rank, Integral)
            or isinstance(use_rank, (bool, np.timedelta64))
            or use_rank <= 0
        ):
            raise ValueError("use_rank must be a positive integer")
        return select_eligible(er, groups, masks, lambda size: use_rank)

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
                set_value(weights, current_index[current_ordering[:use_rank]], 1.0)
                start = diff_loc + 1
        else:
            ordering = neg_er.argsort()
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
                set_value(weights, current_index[current_ordering[:use_rank]], 1)
                start = diff_loc + 1
        else:
            ordering = neg_er.argsort(axis=0)
            set_value(weights, ordering[:use_rank], 1.0)
        return weights

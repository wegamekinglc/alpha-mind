"""
Created on 2017-4-27

@author: cheng.li
"""

import numpy as np
import pytest
from scipy.stats import rankdata

from alphamind.portfolio.rankbuilder import rank_build


def test_strict_rank_groups_columns_and_stable_ties():
    scores = np.array([[4, 1], [5, 3], [4, 2], [1, 4]], dtype="int32")
    groups = np.array(["a", "b", "a", "b"])
    chosen = rank_build(scores, 1, groups, strict_eligibility=True)
    np.testing.assert_array_equal(chosen, [[1, 0], [1, 0], [0, 1], [0, 1]])
    assert chosen.dtype == scores.dtype
    with pytest.raises(ValueError, match="group 1.*column 0.*2.*1"):
        rank_build(
            np.arange(4, 0, -1),
            2,
            np.array([1, 1, 2, 2]),
            np.array([True, False, True, True]),
            strict_eligibility=True,
        )


def test_strict_rank_preserves_score_precision_and_singleton_axes():
    for scores in (np.array([0, 1], "uint64"), np.array([2**53, 2**53 + 1], "int64")):
        chosen = rank_build(scores, np.int64(1), strict_eligibility=True)
        np.testing.assert_array_equal(chosen, [0, 1])
        assert chosen.dtype == np.float64
    row = np.array([[1, 2, 3]], dtype="float32")
    np.testing.assert_array_equal(rank_build(row, 1, strict_eligibility=True), [[1, 1, 1]])
    np.testing.assert_array_equal(rank_build(row, 1), [[0, 0, 1]])
    np.testing.assert_array_equal(rank_build(row, 1, strict_eligibility=False), rank_build(row, 1))


def test_strict_rank_filters_each_signal_before_sizing():
    scores = np.array([[2.0, np.nan], [3.0, np.inf], [1.0, -np.inf], [4.0, 5.0]])
    scores.setflags(write=False)
    mask = np.array([True, True, False, True])
    np.testing.assert_array_equal(
        rank_build(scores, 1, masks=mask, strict_eligibility=True), [[0, 0], [0, 0], [0, 0], [1, 1]]
    )
    with pytest.raises(ValueError, match="all.*column 1.*2.*1"):
        rank_build(scores, 2, masks=mask, strict_eligibility=True)


def test_strict_rank_excludes_missing_scores_per_column():
    scores = np.ma.array(
        [[0, 2], [1, 9], [3, 4]], mask=[[True, False], [False, True], [False, False]]
    )
    tradable = np.array([True, True, False])
    chosen = rank_build(scores, 1, masks=tradable, strict_eligibility=True)
    np.testing.assert_array_equal(chosen, [[0, 1], [1, 0], [0, 0]])
    with pytest.raises(ValueError, match="column 0 requires 2, eligible 1"):
        rank_build(scores, 2, masks=tradable, strict_eligibility=True)
    np.testing.assert_array_equal(scores.mask, [[True, False], [False, True], [False, False]])


def test_strict_rank_rejects_invalid_inputs():
    scores = np.ones(2)
    for k in [0, -1, True, 1.0, None, np.timedelta64(1, "D")]:
        with pytest.raises(ValueError, match="use_rank"):
            rank_build(scores, k, strict_eligibility=True)
    for mask in [[0, 1], [True], [True, None], [[True], [False]]]:
        with pytest.raises(ValueError, match="masks"):
            rank_build(scores, 1, masks=np.array(mask), strict_eligibility=True)
    for groups in [np.array([1]), np.array([1, np.nan]), np.array(["a", None])]:
        with pytest.raises(ValueError, match="groups"):
            rank_build(scores, 1, groups, strict_eligibility=True)
    for invalid in [np.ones((2, 1, 1)), np.array(["a"]), np.ones(2, complex)]:
        with pytest.raises(ValueError):
            rank_build(invalid, 1, strict_eligibility=True)
    with pytest.raises(ValueError, match="strict_eligibility"):
        rank_build(scores, 1, strict_eligibility=1)


class TestRankBuild:
    def setup_method(self):
        self.n_samples = 3000
        self.n_included = 300
        self.n_groups = 30
        self.n_portfolio = range(1, 10)
        self.n_mask = 100

    def test_rank_build(self):
        for n_portfolio in self.n_portfolio:
            x = np.random.randn(self.n_samples, n_portfolio)
            calc_weights = rank_build(x, self.n_included)
            expected_weights = np.zeros((len(x), n_portfolio))
            chosen = (-x).argsort(axis=0).argsort(axis=0) < self.n_included
            for j in range(x.shape[1]):
                expected_weights[chosen[:, j], j] = 1.0
            np.testing.assert_array_almost_equal(calc_weights, expected_weights)

    def test_rank_build_with_group(self):
        n_include = int(self.n_included / self.n_groups)
        for n_portfolio in self.n_portfolio:
            x = np.random.randn(self.n_samples, n_portfolio)
            groups = np.random.randint(self.n_groups, size=self.n_samples)
            calc_weights = rank_build(x, n_include, groups)
            grouped_ordering = np.empty_like(x)
            for group in np.unique(groups):
                mask = groups == group
                grouped_ordering[mask] = np.apply_along_axis(rankdata, 0, -x[mask])
            expected_weights = np.zeros((len(x), n_portfolio))
            chosen = grouped_ordering <= n_include
            for j in range(x.shape[1]):
                expected_weights[chosen[:, j], j] = 1.0
            np.testing.assert_array_almost_equal(calc_weights, expected_weights)

    def test_rank_build_with_masks(self):
        for n_portfolio in self.n_portfolio:
            x = np.random.randn(self.n_samples, n_portfolio)
            choices = np.random.choice(self.n_samples, self.n_mask, replace=False)
            masks = np.full(self.n_samples, True, dtype=bool)
            masks[choices] = False
            calc_weights = rank_build(x, self.n_included, masks=masks)
            expected_weights = np.zeros((len(x), n_portfolio))
            filtered_index = np.arange(len(x))[masks]
            filtered_x = x[masks]
            big_boolen = np.full(x.shape, False, dtype=bool)
            chosen = (-filtered_x).argsort(axis=0).argsort(axis=0) < self.n_included
            big_boolen[filtered_index] = chosen
            for j in range(x.shape[1]):
                expected_weights[big_boolen[:, j], j] = 1.0
            np.testing.assert_array_almost_equal(calc_weights, expected_weights)

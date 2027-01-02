"""
Created on 2017-5-4

@author: cheng.li
"""

import numpy as np
import pytest
from scipy.stats import rankdata

from alphamind.portfolio.percentbuilder import percent_build


def test_strict_percent_uses_original_group_size_and_allows_zero():
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    groups = np.array([1, 1, 2, 2])
    ok = np.array([True, False, True, True])
    chosen = percent_build(scores, 0.5, groups, ok, strict_eligibility=True)
    np.testing.assert_array_equal(chosen, [1, 0, 1, 0])
    with pytest.raises(ValueError, match="group 1.*column 0.*2.*1"):
        percent_build(scores, 1.0, groups, ok, strict_eligibility=True)
    for p in [0.0, 0.49]:
        np.testing.assert_array_equal(
            percent_build(scores, p, groups, np.zeros(4, bool), strict_eligibility=True),
            np.zeros(4),
        )
    with pytest.raises(ValueError, match="all.*column 0.*1.*0"):
        percent_build(scores, 0.25, masks=np.zeros(4, bool), strict_eligibility=True)
    legacy = percent_build(scores, 1.0, groups, ok)
    np.testing.assert_array_equal(legacy, np.ones(4))
    np.testing.assert_array_equal(
        legacy, percent_build(scores, 1.0, groups, ok, strict_eligibility=False)
    )


def test_strict_percent_excludes_missing_scores_without_reducing_quota():
    scores = np.ma.array([0.0, 1.0], mask=[True, False])
    np.testing.assert_array_equal(percent_build(scores, 0.5, strict_eligibility=True), [0.0, 1.0])
    with pytest.raises(ValueError, match="column 0 requires 2, eligible 1"):
        percent_build(scores, 1.0, strict_eligibility=True)


def test_strict_percent_rejects_invalid_proportions():
    for p in (False, "1", -0.1, 1.1, np.inf, np.nan, np.timedelta64(1, "D")):
        with pytest.raises(ValueError, match="percent"):
            percent_build(np.ones(2), p, strict_eligibility=True)


def test_strict_percent_quota_does_not_overflow_a_narrow_scalar():
    scores = np.arange(130)
    np.testing.assert_array_equal(
        percent_build(scores, np.int8(1), strict_eligibility=True), np.ones(130)
    )


class TestPercentBuild:
    def setup_method(self):
        self.n_samples = 3000
        self.p_included = 0.1
        self.n_groups = 30
        self.n_portfolios = range(1, 10)
        self.n_mask = 100

    def test_percent_build(self):
        n_include = int(self.n_samples * self.p_included)
        for n_portfolio in self.n_portfolios:
            x = np.random.randn(self.n_samples, n_portfolio)
            calc_weights = percent_build(x, self.p_included)
            expected_weights = np.zeros((len(x), n_portfolio))
            masks = (-x).argsort(axis=0).argsort(axis=0) < n_include
            for j in range(x.shape[1]):
                expected_weights[masks[:, j], j] = 1.0
            np.testing.assert_array_almost_equal(calc_weights, expected_weights)

    def test_percent_build_with_group(self):
        for n_portfolio in self.n_portfolios:
            x = np.random.randn(self.n_samples, n_portfolio)
            groups = np.random.randint(self.n_groups, size=self.n_samples)
            calc_weights = percent_build(x, self.p_included, groups)
            grouped_ordering = np.empty_like(x)
            grouped_count = np.empty_like(x)
            for group in np.unique(groups):
                mask = groups == group
                grouped_ordering[mask] = np.apply_along_axis(rankdata, 0, -x[mask])
                grouped_count[mask] = mask.sum()
            expected_weights = np.zeros((len(x), n_portfolio))
            n_include = (grouped_count * self.p_included).astype(int)
            masks = grouped_ordering <= n_include
            for j in range(x.shape[1]):
                expected_weights[masks[:, j], j] = 1.0
            np.testing.assert_array_almost_equal(calc_weights, expected_weights)

    def test_percent_build_with_masks(self):
        for n_portfolio in self.n_portfolios:
            x = np.random.randn(self.n_samples, n_portfolio)
            choices = np.random.choice(self.n_samples, self.n_mask, replace=False)
            masks = np.full(self.n_samples, True, dtype=bool)
            masks[choices] = False
            calc_weights = percent_build(x, self.p_included, masks=masks)
            expected_weights = np.zeros((len(x), n_portfolio))
            filtered_index = np.arange(len(x))[masks]
            filtered_x = x[masks]
            big_boolen = np.full(x.shape, False, dtype=bool)
            n_included = int(self.p_included * len(x))
            chosen = (-filtered_x).argsort(axis=0).argsort(axis=0) < n_included
            big_boolen[filtered_index] = chosen
            for j in range(x.shape[1]):
                expected_weights[big_boolen[:, j], j] = 1.0
            np.testing.assert_array_almost_equal(calc_weights, expected_weights)

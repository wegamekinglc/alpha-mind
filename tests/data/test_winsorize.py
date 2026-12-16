"""
Created on 2017-4-25

@author: cheng.li
"""

import importlib
import subprocess
import sys

import numpy as np
import pytest

from alphamind.data.winsorize import NormalWinsorizer, winsorize_normal

winsorize_module = importlib.import_module("alphamind.data.winsorize")


class TestWinsorize:
    def setup_method(self):
        np.random.seed(10)
        self.x = np.random.randn(3000, 10)
        self.groups = np.random.randint(10, 30, size=3000)
        self.num_stds = 2

    def test_winsorize_normal(self):
        calc_winsorized = winsorize_normal(self.x, self.num_stds)
        std_values = self.x.std(axis=0, ddof=1)
        mean_value = self.x.mean(axis=0)
        lower_bound = mean_value - self.num_stds * std_values
        upper_bound = mean_value + self.num_stds * std_values
        for i in range(np.size(calc_winsorized, 1)):
            col_data = self.x[:, i]
            col_data[col_data > upper_bound[i]] = upper_bound[i]
            col_data[col_data < lower_bound[i]] = lower_bound[i]
            calculated_col = calc_winsorized[:, i]
            np.testing.assert_array_almost_equal(col_data, calculated_col)

    def test_winsorize_normal_with_interp(self):
        calc_winsorized = winsorize_normal(self.x, self.num_stds, method="interp")
        std_values = self.x.std(axis=0, ddof=1)
        mean_value = self.x.mean(axis=0)
        lower_bound = mean_value - self.num_stds * std_values
        upper_bound = mean_value + self.num_stds * std_values
        for i in range(np.size(calc_winsorized, 1)):
            col_data = self.x[:, i].copy()
            idx = col_data > upper_bound[i]
            u_values = col_data[idx]
            q_values = u_values.argsort().argsort()
            if len(q_values) > 0:
                col_data[idx] = upper_bound[i] + q_values / len(q_values) * 0.5 * std_values[i]
            idx = col_data < lower_bound[i]
            l_values = col_data[idx]
            q_values = (-l_values).argsort().argsort()
            if len(q_values) > 0:
                col_data[idx] = lower_bound[i] - q_values / len(q_values) * 0.5 * std_values[i]
            calculated_col = calc_winsorized[:, i]
            np.testing.assert_array_almost_equal(col_data, calculated_col)

    def test_winsorize_normal_with_group(self):
        cal_winsorized = winsorize_normal(self.x, self.num_stds, groups=self.groups)

        def impl(x):
            std_values = x.std(axis=0, ddof=1)
            mean_value = x.mean(axis=0)
            lower_bound = mean_value - self.num_stds * std_values
            upper_bound = mean_value + self.num_stds * std_values
            res = np.where(x > upper_bound, upper_bound, x)
            res = np.where(res < lower_bound, lower_bound, res)
            return res

        exp_winsorized = np.empty_like(self.x)
        for group in np.unique(self.groups):
            mask = self.groups == group
            exp_winsorized[mask] = impl(self.x[mask])
        np.testing.assert_array_almost_equal(cal_winsorized, exp_winsorized)

    def test_winsorize_normal_with_group_and_interp(self):
        cal_winsorized = winsorize_normal(
            self.x, self.num_stds, groups=self.groups, method="interp"
        )

        def impl(x):
            result = np.empty_like(x)
            for column in range(x.shape[1]):
                values = x[:, column]
                std = values.std(ddof=1)
                mean = values.mean()
                lower = mean - self.num_stds * std
                upper = mean + self.num_stds * std
                col_data = values.copy()
                idx = col_data > upper
                q_values = col_data[idx].argsort().argsort()
                if len(q_values) > 0:
                    col_data[idx] = upper + q_values / len(q_values) * 0.5 * std
                idx = col_data < lower
                q_values = (-col_data[idx]).argsort().argsort()
                if len(q_values) > 0:
                    col_data[idx] = lower - q_values / len(q_values) * 0.5 * std
                result[:, column] = col_data
            return result

        exp_winsorized = np.empty_like(self.x)
        for group in np.unique(self.groups):
            mask = self.groups == group
            exp_winsorized[mask] = impl(self.x[mask])
        np.testing.assert_array_almost_equal(cal_winsorized, exp_winsorized)

    def test_normal_winsorizer(self):
        s = NormalWinsorizer(num_stds=self.num_stds)
        s.fit(self.x)
        calc_winsorized1 = s.transform(self.x)
        calc_winsorized2 = s(self.x)
        std_values = self.x.std(axis=0, ddof=1)
        mean_value = self.x.mean(axis=0)
        lower_bound = mean_value - self.num_stds * std_values
        upper_bound = mean_value + self.num_stds * std_values
        for i in range(np.size(calc_winsorized1, 1)):
            col_data = self.x[:, i]
            col_data[col_data > upper_bound[i]] = upper_bound[i]
            col_data[col_data < lower_bound[i]] = lower_bound[i]
            calculated_col = calc_winsorized1[:, i]
            np.testing.assert_array_almost_equal(col_data, calculated_col)
            calculated_col = calc_winsorized2[:, i]
            np.testing.assert_array_almost_equal(col_data, calculated_col)


def test_normal_winsorizer_interp_supports_noncontiguous_group_labels():
    code = """
import numpy as np
from alphamind.data.winsorize import NormalWinsorizer, winsorize_normal
values = np.array([[1.0], [3.0], [20.0], [10.0], [14.0], [40.0]])
groups = np.array([10, 10, 10, 20, 20, 20])
model = NormalWinsorizer(num_stds=1, method='interp')
model.fit(values, groups)
expected = winsorize_normal(values, num_stds=1, groups=groups, method='interp')
np.testing.assert_allclose(model.transform(values, groups), expected)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )

    assert result.returncode == 0, result.stderr


def _expected_fitted_interp(model, values, groups):
    expected = values.copy()
    for label in np.unique(groups):
        fitted_index = np.flatnonzero(model.labels == label).item()
        rows = np.flatnonzero(groups == label)
        for column in range(values.shape[1]):
            target = values[rows, column].copy()
            mean = model.mean[fitted_index, column]
            std = model.std[fitted_index, column]
            upper = mean + model.num_stds * std
            lower = mean - model.num_stds * std
            high = target > upper
            if high.any():
                ranks = target[high].argsort().argsort()
                target[high] = upper + ranks / high.sum() * model.interval * std
            low = target < lower
            if low.any():
                ranks = (-target[low]).argsort().argsort()
                target[low] = lower - ranks / low.sum() * model.interval * std
            expected[rows, column] = target
    return expected


def test_normal_winsorizer_interp_preserves_fitted_group_semantics():
    base = np.array(
        [
            0.0,
            0.0,
            10.0,
            10.0,
            10.0,
            10.0,
            np.nan,
            1.0,
            2.0,
            3.0,
            4.0,
            20.0,
            -20.0,
            -1.0,
            0.0,
            0.0,
            1.0,
            20.0,
        ]
    )
    values = np.column_stack((base, 2 * base))
    groups = np.repeat([10, 20, 30], 6)
    model = NormalWinsorizer(num_stds=0, method="interp")
    model.fit(values, groups)
    shuffled = np.array([17, 0, 12, 6, 3, 15, 1, 9, 5, 14, 2, 7, 16, 4, 11, 8, 13, 10])
    selections = [
        np.arange(len(groups)),
        shuffled,
        np.arange(12, 18),
        np.array([16, 2, 13, 4, 17, 0]),
    ]
    for selection in selections:
        current_values = values[selection]
        current_groups = groups[selection]
        original_values = current_values.copy()
        original_groups = current_groups.copy()
        actual = model.transform(current_values, current_groups)
        expected = _expected_fitted_interp(model, current_values, current_groups)
        np.testing.assert_allclose(actual, expected, atol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(current_values, original_values)
        np.testing.assert_array_equal(current_groups, original_groups)

    with pytest.raises(ValueError, match="group label not found"):
        model.transform(values[:1], np.array([40]))


def test_normal_winsorizer_interp_reuses_fitted_group_lookup(monkeypatch):
    values = np.array([[1.0], [3.0], [20.0], [10.0], [14.0], [40.0]])
    groups = np.array([10, 10, 10, 20, 20, 20])
    model = NormalWinsorizer(num_stds=1, method="interp")
    model.fit(values, groups)
    expected = model.transform(values, groups)

    def unexpected_mapping(groups):
        raise AssertionError("transform remapped the original group labels")

    monkeypatch.setattr(winsorize_module, "group_mapping", unexpected_mapping)
    np.testing.assert_allclose(model.transform(values, groups), expected)


@pytest.mark.parametrize("dtype", [np.int8, np.int64])
@pytest.mark.parametrize(
    ("groups", "values", "expected"),
    [
        ([0, -128, -1], [0, -128, -1], [0, -128, -1]),
        ([-128, 0, -1], [-128, 0, -1], [-128, 0, -1]),
        ([0], [0], [0]),
        ([0, -128, 0, -128, -1], [4, -125, 2, -123, -1], [1.25, -127, 1, -126.75, -1]),
    ],
)
def test_interp_keeps_high_fitted_positions_distinct(dtype, groups, values, expected):
    labels = np.arange(-128, 128).astype(dtype)
    train = labels.astype(float)[:, None] + [-1, 0, 1]
    model = NormalWinsorizer(num_stds=1, method="interp")
    model.fit(train.reshape(-1, 1), np.repeat(labels, 3))

    actual = model.transform(np.array(values, dtype=float)[:, None], np.array(groups, dtype=dtype))
    np.testing.assert_array_equal(actual, np.array(expected)[:, None])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_interp_uses_fitted_bounds_and_transform_tail_ranks(dtype):
    labels = np.arange(1000) * 13 + 3
    centers = np.arange(1000)[:, None, None]
    train = (centers + np.array([[-2, -4], [0, 0], [2, 4]])).astype(dtype)
    model = NormalWinsorizer(num_stds=1, interval=0.75, method="interp")
    model.fit(train.reshape(-1, 2), np.repeat(labels, 3))

    indices = np.array([999, 0, 0, 999, 0, 999, 999, 0, 999, 0])
    groups = labels[indices]
    values = (
        indices[:, None]
        + np.array(
            [
                [7, -9],
                [-6, 12],
                [9, -8],
                [7, 6],
                [5, np.nan],
                [-4, -9],
                [4, -7],
                [-8, 7],
                [np.nan, 0],
                [0, 12],
            ]
        )
    ).astype(dtype)
    expected = values.copy()
    for k in (0, 999):
        for j, fitted in enumerate(train[k].T):
            std = fitted.std(ddof=1)
            for sign in (-1, 1):
                bound = fitted.mean() + sign * std
                rows = np.flatnonzero((indices == k) & (sign * (values[:, j] - bound) > 0))
                order = rows[np.argsort(sign * values[rows, j], kind="stable")]
                if len(order):
                    ranks = np.arange(len(order)) / len(order)
                    expected[order, j] = bound + sign * ranks * model.interval * std

    values.flags.writeable = groups.flags.writeable = False
    actual = model.transform(values, groups)
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_interp_does_not_scan_for_absent_fitted_groups(monkeypatch):
    groups = np.array([999, 0, 999, 0])
    values = np.array([[3.0], [-4.0], [5.0], [-2.0]])
    where = np.where

    def check_scan(mask):
        assert mask.any(), "full scan for a missing fitted group"
        return where(mask)

    # Inspect the Python version of the Numba kernel without timing compilation or execution.
    monkeypatch.setattr(np, "where", check_scan)
    winsorize_module.interp_values_2d.py_func(
        values, groups, np.zeros_like(values), np.ones_like(values)
    )

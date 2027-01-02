import numpy as np
import pyarrow as pa
import pytest

import alphamind.api as am
from alphamind.analysis.factoranalysis import factor_analysis
from alphamind.data.arrow import column_values
from alphamind.data.neutralize import neutralize
from alphamind.data.processing import factor_processing
from alphamind.data.standardize import standardize
from alphamind.data.winsorize import winsorize_normal
from alphamind.portfolio.constraints import Constraints


@pytest.mark.parametrize("factor", [True, False])
def test_strict_analysis_ranks_once_with_full_benchmark(factor):
    def analyze(scores, **kwargs):
        if factor:
            return am.factor_analysis(
                pa.table({"x": scores}), np.ones(1), pre_process=[], post_process=[], **kwargs
            )
        return am.er_portfolio_analysis(scores, dx_return=None, **kwargs)

    scores = np.array([2.0, 1.0])
    options = dict(
        method="rank",
        industry=np.array(["s", "s"]),
        is_tradable=np.array([True, False]),
        benchmark=np.full(2, 0.5),
        use_rank=2,
        detail_analysis=False,
    )
    legacy, detail = analyze(scores, **options)
    assert detail is None and legacy["weight"].to_pylist() == [0.5, 0.5]
    assert legacy.equals(analyze(scores, **options, strict_eligibility=False)[0])
    options["strict_eligibility"] = True
    with pytest.raises(ValueError, match="all.*column 0.*2.*1"):
        analyze(scores, **options)
    assert analyze(scores, **dict(options, use_rank=1))[0]["weight"].to_pylist() == [1.0, 0.0]

    scores = np.arange(4.0, 0.0, -1.0)
    options.update(
        industry=np.array([1, 1, 2, 2]),
        benchmark=np.full(4, 0.2),
        is_tradable=np.array([True, False, True, True]),
    )
    target, detail = analyze(scores, **options)
    assert detail is None and target.column_names == ["weight", "industry", "er"]
    assert target["weight"].to_pylist() == [0.4, 0.0, 0.4, 0.0]
    options.pop("is_tradable")
    assert analyze(scores, **options)[0]["weight"].to_pylist() == [0.4, 0.4, 0.0, 0.0]
    for change in [
        dict(groups=options["industry"]),
        dict(method="ls"),
        dict(benchmark=None),
        dict(benchmark=np.ones(3)),
        dict(benchmark=np.full(4, np.inf)),
    ]:
        with pytest.raises(ValueError):
            analyze(scores, **dict(options, **change))
    options.pop("use_rank")
    with pytest.raises(ValueError, match="use_rank"):
        analyze(scores, **options)


def test_strict_analysis_excludes_missing_score_and_keeps_arrow_null():
    target, _ = am.er_portfolio_analysis(
        np.ma.array([0.0, 1.0], mask=[True, False]),
        np.array([1, 1]),
        None,
        benchmark=np.array([0.5, 0.5]),
        detail_analysis=False,
        method="rank",
        use_rank=1,
        strict_eligibility=True,
    )
    assert target["er"].to_pylist() == [None, 1.0]
    assert target["weight"].to_pylist() == [0.0, 1.0]


@pytest.mark.parametrize("factor", [False, True])
def test_strict_benchmark_requires_complete_weights_and_finite_total(factor):
    def analyze(budget):
        opts = dict(
            industry=np.ones(2),
            method="rank",
            use_rank=1,
            benchmark=budget,
            strict_eligibility=True,
            detail_analysis=False,
        )
        scores = np.array([1.0, 2.0])
        if factor:
            return am.factor_analysis(
                pa.table({"x": scores}), np.ones(1), pre_process=[], post_process=[], **opts
            )[0]
        return am.er_portfolio_analysis(scores, dx_return=None, **opts)[0]

    with pytest.raises(ValueError, match="benchmark"):
        analyze(np.ma.array([0.5, 99.0], mask=[False, True]))
    with np.errstate(over="raise", invalid="raise"):
        for budget in (np.array([50000, 50000], np.float16), np.full(2, 2**62, np.int64)):
            assert analyze(budget)["weight"].to_pylist() == [0.0, budget.astype(float).sum()]
        with pytest.raises(ValueError, match="benchmark"):
            analyze(np.full(2, np.finfo(float).max))


def test_strict_factor_selection_uses_processed_score_before_settlement():
    target, detail = am.factor_analysis(
        pa.table({"x": [1.0, 2.0, 3.0, 4.0]}),
        np.ones(1),
        np.array([2, 2, 1, 1]),
        d1returns=np.arange(4.0),
        benchmark=np.full(4, 0.25),
        method="rank",
        use_rank=1,
        pre_process=[],
        post_process=[lambda x, groups: np.where(x == 4, np.inf, -x)],
        strict_eligibility=True,
    )
    assert target["weight"].to_pylist() == [1.0, 0.0, 0.0, 0.0]
    assert detail.column_names == ["industry", "er", "ic"]
    assert detail["industry"].to_pylist() == ["1", "2", "total"]


class TestFactorAnalysis:
    def setup_method(self):
        rng = np.random.default_rng(42)
        self.raw_factor = rng.normal(size=(1000, 1))
        self.risk_factor = rng.normal(size=(1000, 3))
        self.d1returns = rng.normal(size=(1000, 1))

    def test_factor_processing(self):
        new_factor = factor_processing(self.raw_factor)
        np.testing.assert_array_almost_equal(new_factor, self.raw_factor)
        new_factor = factor_processing(self.raw_factor, pre_process=[standardize, winsorize_normal])
        np.testing.assert_array_almost_equal(
            new_factor, winsorize_normal(standardize(self.raw_factor))
        )
        new_factor = factor_processing(
            self.raw_factor,
            pre_process=[standardize, winsorize_normal],
            risk_factors=self.risk_factor,
        )
        np.testing.assert_array_almost_equal(
            new_factor, neutralize(self.risk_factor, winsorize_normal(standardize(self.raw_factor)))
        )

    def _constraints(self, benchmark):
        constraints = Constraints()
        names = np.array(["a", "b", "c"])
        constraints.add_exposure(names, self.risk_factor)
        targets = self.risk_factor.T @ benchmark
        for index, name in enumerate(names):
            constraints.set_constraints(name, targets[index], targets[index])
        return constraints

    def test_factor_analysis(self):
        benchmark = np.random.default_rng(7).integers(50, size=1000).astype(float)
        benchmark /= benchmark.sum()
        industry = np.random.default_rng(8).integers(30, size=1000)
        factors = pa.table({"f0": self.raw_factor.flatten()})
        weight_table, analysis_table = factor_analysis(
            factors,
            np.array([1.0]),
            d1returns=self.d1returns,
            industry=industry,
            benchmark=benchmark,
            risk_exp=self.risk_factor,
            constraints=self._constraints(benchmark),
        )
        weight = column_values(weight_table, "weight")
        analysis_er = column_values(analysis_table, "er")

        assert analysis_er.sum() / analysis_er[-1] == pytest.approx(2.0)
        np.testing.assert_array_almost_equal(
            weight @ self.risk_factor, benchmark @ self.risk_factor
        )
        assert weight @ self.raw_factor.flatten() > benchmark @ self.raw_factor.flatten()

    def test_factor_analysis_with_several_factors(self):
        benchmark = np.random.default_rng(7).integers(50, size=1000).astype(float)
        benchmark /= benchmark.sum()
        industry = np.random.default_rng(8).integers(30, size=1000)
        values = np.random.default_rng(9).normal(size=(1000, 2))
        factors = pa.table({"f0": values[:, 0], "f1": values[:, 1]})
        weight_table, analysis_table = factor_analysis(
            factors,
            np.array([0.2, 0.8]),
            d1returns=self.d1returns,
            industry=industry,
            benchmark=benchmark,
            risk_exp=self.risk_factor,
            constraints=self._constraints(benchmark),
        )
        weight = column_values(weight_table, "weight")
        analysis_er = column_values(analysis_table, "er")

        assert analysis_er.sum() / analysis_er[-1] == pytest.approx(2.0)
        np.testing.assert_array_almost_equal(
            weight @ self.risk_factor, benchmark @ self.risk_factor
        )

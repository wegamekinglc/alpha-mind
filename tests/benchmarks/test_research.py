"""Check the numerical outputs, setup boundaries and CLI for the research cases."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from alphamind.benchmarks.runner import WORKLOADS, main, run_case

SNAPSHOTS = {
    "research_snapshot_float32": (pa.float32(), [0, 1, 2, 3]),
    "research_snapshot_float32_mixed": (pa.float32(), [0, 1, 600002, 600003]),
    "research_snapshot_float32_high": (pa.float32(), [600000, 600001, 600002, 600003]),
    "research_snapshot_int64": (pa.int64(), [0, 1, 2, 3]),
}

CASES = [
    "research_membership",
    "research_uniqueness",
    "research_walk_forward",
    "research_cpcv",
    "research_importance",
    "research_barriers",
    "research_portfolio",
    "research_selection",
    "research_hrp",
]


@pytest.mark.parametrize("case", CASES)
def test_research_benchmark_operates_on_uneven_panels(case):
    run = WORKLOADS[case](101)
    result = run()
    repeated = run()
    if case == "research_membership":
        assert result.num_rows == 101
        assert result["rank"].null_count > 0
        assert result["lag_rank"].null_count > result["rank"].null_count
        assert result.equals(repeated)
    elif case == "research_uniqueness":
        assert len(result) == 101
        assert pc.mean(result["sample_weight"]).as_py() == pytest.approx(1.0)
        assert pc.min(result["uniqueness"]).as_py() == pytest.approx(1 / 3)
        assert result.equals(repeated)
    elif case == "research_walk_forward":
        assert len(result["folds"]) == 3
        assert result["folds"]["immature"].to_pylist() == [12] * 3
        assert result["predictions"].equals(repeated["predictions"])
    elif case == "research_cpcv":
        assert len(result["folds"]) == 15
        assert result["predictions"].num_rows == 505
        assert pc.sum(result["folds"]["purged"]).as_py() > 0
        assert result["predictions"].equals(repeated["predictions"])
    elif case == "research_importance":
        assert len(result) == 6 and result.equals(repeated)
        assert np.isfinite(result["permutation_increase"].to_numpy()).all()
    elif case == "research_barriers":
        assert len(result) == 101 and result.equals(repeated)
        assert "censored" in result["touch"].to_pylist()
        assert result["label_end_date"].null_count > 0
    elif case == "research_portfolio":
        assert len(result["positions"]) == 101
        fees = result["performance"]["transaction_cost"].to_numpy()
        assert fees[0] == pytest.approx(0.001)
        assert len(result["attribution"]) == 24
        np.testing.assert_allclose(result["performance"]["nav"], repeated["performance"]["nav"])
    elif case == "research_selection":
        assert len(result["splits"]) == 70
        assert 0 <= result["pbo"] <= 1
        assert result["splits"].equals(repeated["splits"])
    else:
        assert len(result) == 8 and result.equals(repeated)
        assert pc.sum(result["weight"]).as_py() == pytest.approx(1.0)


@pytest.mark.parametrize("case", SNAPSHOTS)
def test_snapshot_benchmark_aligns_independently_shuffled_returns(case):
    run = WORKLOADS[case](399)
    holdings, returns = run.args
    assert not holdings["trade_date"].equals(returns["trade_date"])
    report = run()
    positions = report["positions"]
    dtype, codes = SNAPSHOTS[case]
    assert positions["code"].combine_chunks().equals(pa.array((codes * 100)[:-1], type=dtype))
    np.testing.assert_allclose(positions["dx"][:4], np.log1p([-0.003, -0.002, -0.001, 0]))
    performance = report["performance"]
    assert len(performance) == 100
    np.testing.assert_allclose(performance["turn_over"][:2], [1.0, 0.6])
    np.testing.assert_allclose(performance["nav"][0].as_py(), 0.998)
    assert run()["positions"].equals(positions)


@pytest.mark.parametrize("case", [*CASES, *SNAPSHOTS])
def test_research_smallest_smoke_reports_actual_row_count(case):
    result = run_case(case, size=1, samples=1, warmup=0)
    assert result["size"] == {
        "research_walk_forward": 16,
        "research_cpcv": 16,
        "research_importance": 16,
        "research_selection": 8,
        "research_hrp": 2,
    }.get(case, 1)
    assert result["rows_per_second"] == result["size"] / result["median_seconds"]


def test_research_suite_uses_public_cli_and_report_schema(tmp_path):
    assert (
        main(
            [
                "--size",
                "100",
                "--output",
                str(tmp_path),
                "--samples",
                "2",
                "--warmup",
                "1",
                "--case",
                "research_uniqueness",
                "--case",
                "research_selection",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "results.json").read_text())
    assert [case["name"] for case in report["results"]] == [
        "research_uniqueness",
        "research_selection",
    ]
    assert all(len(case["seconds"]) == 2 for case in report["results"])
    assert "research_selection" in (tmp_path / "summary.md").read_text()


def test_research_input_generation_is_outside_the_timed_region(monkeypatch):
    from alphamind.benchmarks import research

    inputs = []
    original = research.sample_uniqueness

    def record(events, **options):
        inputs.append(events)
        return original(events, **options)

    monkeypatch.setattr(research, "sample_uniqueness", record)
    operation = WORKLOADS["research_uniqueness"](83)
    assert not inputs
    operation()
    operation()
    assert inputs[0] is inputs[1] and isinstance(inputs[0], pa.Table)
    assert len(inputs[0]) == 83

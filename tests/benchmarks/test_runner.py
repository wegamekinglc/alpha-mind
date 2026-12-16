import datetime as dt
import json

import numpy as np
import pyarrow.compute as pc
import pytest

from alphamind.benchmarks import runner
from alphamind.benchmarks.runner import WORKLOADS, get_parser, main, run_case, run_suite
from alphamind.strategy.intraday import run_intraday_backtest


def test_benchmark_case_collects_repeated_samples():
    result = run_case("standardize", size=64, samples=3, warmup=1)
    assert result["name"] == "standardize"
    assert result["size"] == 64
    assert len(result["seconds"]) == 3
    assert result["min_seconds"] <= result["median_seconds"] <= result["max_seconds"]
    assert result["rows_per_second"] > 0


def test_benchmark_suite_writes_machine_and_human_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "test-sha")
    report = run_suite(tmp_path, size=64, samples=2, warmup=1, cases=["standardize", "calc_flow"])

    restored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert restored == report
    assert restored["git_sha"] == "test-sha"
    assert [case["name"] for case in restored["results"]] == ["standardize", "calc_flow"]
    assert "standardize" in summary
    assert "calc_flow" in summary


def test_benchmark_cli_supports_case_selection(tmp_path):
    args = get_parser().parse_args(
        ["--case", "standardize", "--size", "32", "--samples", "1", "--warmup", "0"]
    )
    assert args.cases == ["standardize"]
    assert (
        main(
            [
                "--case",
                "standardize",
                "--size",
                "32",
                "--samples",
                "1",
                "--warmup",
                "0",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "results.json").is_file()


def test_benchmark_rejects_invalid_sampling_parameters():
    for kwargs in ({"size": 0}, {"samples": 0}, {"warmup": -1}):
        with pytest.raises(ValueError):
            run_case("standardize", **{"size": 16, **kwargs})


@pytest.mark.parametrize(
    ("case", "ordered"),
    [
        ("winsorize_grouped_interp", True),
        ("winsorize_grouped_interp_shuffled", False),
    ],
)
def test_grouped_winsorize_benchmarks_construct_and_fit_before_timing(case, ordered, monkeypatch):
    models = []

    class RecordingWinsorizer:
        def __init__(self, method, ddof):
            assert method == "interp"
            assert ddof == 1
            self.fit_calls = 0
            self.transform_calls = 0
            models.append(self)

        def fit(self, values, groups):
            self.fit_calls += 1
            self.values = values
            self.groups = groups

        def transform(self, values, groups):
            self.transform_calls += 1
            assert values is self.values
            assert groups is self.groups
            return values

    monkeypatch.setattr(runner, "NormalWinsorizer", RecordingWinsorizer)
    operation = WORKLOADS[case](200)
    model = models[0]
    assert model.fit_calls == 1
    assert model.transform_calls == 0
    assert model.values.shape == (200, 4)
    is_ordered = bool(np.all(model.groups[:-1] <= model.groups[1:]))
    assert is_ordered is ordered

    assert operation() is model.values
    assert model.fit_calls == 1
    assert model.transform_calls == 1


def test_sparse_interp_benchmark_times_only_shuffled_subset(monkeypatch):
    calls = []

    class RecordingWinsorizer:
        def __init__(self, method):
            assert method == "interp"

        def fit(self, values, groups):
            calls.append(("fit", values, groups))

        def transform(self, values, groups):
            calls.append(("transform", values, groups))

    monkeypatch.setattr(runner, "NormalWinsorizer", RecordingWinsorizer)
    result = run_case("winsorize_grouped_interp_sparse", size=20000, samples=2, warmup=1)
    assert [call[0] for call in calls] == ["fit", "transform", "transform", "transform"]
    _, train, fitted = calls[0]
    _, values, groups = calls[1]
    assert train.shape == (200000, 4)
    assert values.shape == (20000, 4)
    assert all(x is values and g is groups for _, x, g in calls[2:])
    labels = np.unique(fitted)
    assert len(labels) == 1000
    np.testing.assert_array_equal(np.unique(groups), labels[np.linspace(0, 999, 100, dtype=int)])
    assert np.any(groups[:-1] > groups[1:])
    assert result["size"] == 20000
    assert result["rows_per_second"] == 20000 / result["median_seconds"]


@pytest.mark.parametrize(
    "case",
    [
        "winsorize_grouped_interp",
        "winsorize_grouped_interp_shuffled",
        "winsorize_grouped_interp_sparse",
    ],
)
def test_grouped_winsorize_benchmarks_support_a_single_row(case):
    result = run_case(case, size=1, samples=1, warmup=0)
    assert result["size"] == 1
    assert result["median_seconds"] > 0


def test_default_benchmark_suite_runs_and_displays_all_workloads(tmp_path, capsys):
    assert main(["--size", "16", "--samples", "1", "--warmup", "0", "--output", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert [result["name"] for result in report["results"]] == list(WORKLOADS)
    assert all(result["median_seconds"] > 0 for result in report["results"])
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert capsys.readouterr().out.endswith(summary)


@pytest.mark.parametrize(
    ("case", "size", "stride", "gap_minutes"),
    [
        ("backtest_daily", 1, 1, set()),
        ("backtest_daily", 1009, 1, {1440, 4320}),
        ("backtest_intraday", 1, 6, set()),
        ("backtest_intraday", 5003, 6, {5, 95, 1115}),
    ],
)
def test_backtest_benchmarks_replay_exact_price_rows(case, size, stride, gap_minutes, monkeypatch):
    inputs = {}

    def record_inputs(bars, targets, *, transaction_cost_bps):
        inputs.update(bars=bars, targets=targets, fee=transaction_cost_bps)
        return run_intraday_backtest(bars, targets, transaction_cost_bps=transaction_cost_bps)

    monkeypatch.setattr(runner, "run_intraday_backtest", record_inputs)
    operation = WORKLOADS[case](size)
    assert not inputs
    performance, positions = operation()

    bars, targets = inputs["bars"], inputs["targets"]
    assert bars.num_rows == size
    assert inputs["fee"] == 5.0
    times = pc.unique(bars["timestamp"]).to_pylist()
    assert all(timestamp.weekday() < 5 for timestamp in times)
    gaps = {later - earlier for earlier, later in zip(times, times[1:])}
    assert gaps == {dt.timedelta(minutes=minutes) for minutes in gap_minutes}
    assert pc.unique(targets["timestamp"]).to_pylist() == times[:-1:stride]
    assert performance["timestamp"].to_pylist() == times
    fills = zip(performance["signal_timestamp"].to_pylist(), times)
    assert [(signal, timestamp) for signal, timestamp in fills if signal is not None] == [
        (times[index], times[index + 1]) for index in range(0, len(times) - 1, stride)
    ]
    assert bool(positions.num_rows) == (size > 1)

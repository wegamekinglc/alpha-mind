import datetime as dt
import json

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

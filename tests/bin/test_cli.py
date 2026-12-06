import logging
import math
import shutil
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sqlalchemy as sa

from alphamind.bin.cli import get_parser, main
from alphamind.data.dbmodel import models


def test_cli_parser_requires_subcommand():
    parser = get_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    args = parser.parse_args(["initdb", "--url", "sqlite:///:memory:"])
    assert args.subcommand == "initdb"
    assert args.url == "sqlite:///:memory:"


def test_initdb_creates_complete_schema(tmp_path):
    url = "sqlite+pysqlite:///" + str(tmp_path / "cli.sqlite")
    main(["initdb", "--url", url])

    inspector = sa.inspect(sa.create_engine(url))
    tables = set(inspector.get_table_names())
    assert models.Market.__tablename__ in tables
    assert models.FactorMaster.__tablename__ in tables
    assert models.RiskExposure.__tablename__ in tables


def test_initdb_redacts_database_password(monkeypatch, caplog):
    from alphamind.bin import cli

    url = "postgresql+psycopg2://alpha:secret@localhost/alpha"
    engine = object()
    created = []
    monkeypatch.setattr(cli, "create_engine", lambda actual: engine)
    monkeypatch.setattr(cli.models.Base.metadata, "create_all", created.append)

    with caplog.at_level(logging.INFO, logger="ALPHA_MIND"):
        main(["initdb", "--url", url])

    assert created == [engine]
    assert "secret" not in caplog.text
    assert "postgresql+psycopg2://alpha:***@localhost/alpha" in caplog.text


@pytest.fixture
def rank_inputs():
    return (
        pa.table(
            {
                "trade_date": ["2026-01-07", "2026-01-06", "2026-01-06", "2026-01-07"],
                "code": ["000002", "000002", "000001", "000001"],
                "score": [2.0, 1.0, 1.0, 0.0],
                "dx": [math.log(1.03), math.log(0.9), math.log(1.2), math.log(0.99)],
            }
        ),
        pa.table(
            {
                "trade_date": ["2026-01-07", "2026-01-06"],
                "period_end": ["2026-01-09", "2026-01-07"],
            }
        ),
    )


@pytest.fixture
def require_atomic_publication(tmp_path):
    from alphamind.bin.cli import _publish_directory

    probe = tmp_path / "publication-probe"
    source = probe / "source"
    source.mkdir(parents=True)
    try:
        _publish_directory(source, probe / "destination")
    except OSError as exc:
        if "Atomic no-replace publication is unavailable" in str(exc):
            pytest.skip(str(exc))
        raise


def rank_command(directory, panel, schedule, top_n, *, output=None):
    directory.mkdir(exist_ok=True)
    panel_path = directory / "panel.parquet"
    schedule_path = directory / "schedule.parquet"
    pq.write_table(panel, panel_path)
    pq.write_table(schedule, schedule_path)
    output = output if output is not None else directory / "result"
    return [
        "backtest-parquet",
        "--panel",
        str(panel_path),
        "--schedule",
        str(schedule_path),
        "--top-n",
        str(top_n),
        "--output",
        str(output),
    ], output


@pytest.mark.usefixtures("require_atomic_publication")
def test_backtest_parquet_installed_cli_and_settlement(tmp_path, rank_inputs):
    panel, schedule = rank_inputs
    args, output = rank_command(tmp_path, panel, schedule, 1)
    result = subprocess.run([shutil.which("alphamind"), *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    from alphamind.api import run_rank_backtest

    returns, positions = run_rank_backtest(panel, schedule, top_n=1)
    assert pq.read_table(output / "positions.parquet").equals(positions)
    assert pq.read_table(output / "returns.parquet").equals(returns)
    assert positions["code"].to_pylist() == ["000001", "000002"]
    assert returns["turn_over"].to_pylist() == [1.0, 2.0]
    assert returns["period_end"][-1].as_py().isoformat() == "2026-01-09T00:00:00+00:00"
    assert returns["return"].to_pylist() == pytest.approx([math.log(1.2), math.log(1.03)])
    mixed_returns, _ = run_rank_backtest(panel, schedule, top_n=2)
    assert mixed_returns["return"][0].as_py() == pytest.approx(math.log(1.05))


def assert_rank_error(args, message, capsys):
    with pytest.raises(SystemExit) as failure:
        main(args)
    assert failure.value.code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "codes,score,dx,error",
    [
        (["000001"], [1.0], [-40.0], None),
        (["000001"], [1.0], [1000.0], None),
        (["000001", "000002"], [1.0, 2.0], [None, 0.32], None),
        (["000001", "000002"], [2.0, 1.0], [None, 0.32], "000001"),
        ([b"000001"], [1.0], [0.1], "code"),
    ],
)
def test_backtest_parquet_score_and_return_parity(
    tmp_path, capsys, codes, score, dx, error, request
):
    from alphamind.api import run_rank_backtest

    panel = pa.table(
        {"trade_date": ["2026-01-06"] * len(codes), "code": codes, "score": score, "dx": dx}
    )
    schedule = pa.table({"trade_date": ["2026-01-06"], "period_end": ["2026-01-07"]})
    args, output = rank_command(tmp_path, panel, schedule, 1)
    if error:
        with pytest.raises(ValueError, match=error):
            run_rank_backtest(panel, schedule, top_n=1)
        assert_rank_error(args, error, capsys)
        assert not output.exists()
    else:
        request.getfixturevalue("require_atomic_publication")
        expected = run_rank_backtest(panel, schedule, top_n=1)
        main(args)
        assert pq.read_table(output / "returns.parquet").equals(expected[0])
        assert pq.read_table(output / "positions.parquet").equals(expected[1])
        assert expected[1]["code"].to_pylist() == [codes[-1]]
        actual = expected[0]["return"][0].as_py()
        assert math.isfinite(actual) and math.isclose(actual, dx[-1], rel_tol=0, abs_tol=1e-12)


@pytest.mark.parametrize(
    "field", ["trade_date", "period_end", "panel trade_date", "duplicate", None]
)
def test_backtest_parquet_utc_normalization(tmp_path, capsys, field, request):
    import datetime as dt

    from alphamind.api import run_rank_backtest

    tz = dt.timezone(dt.timedelta(hours=8))
    decision = dt.datetime(2026, 1, 6, 8 if field != "trade_date" else 0, tzinfo=tz)
    end = dt.datetime(2026, 1, 7, 8 if field != "period_end" else 0, tzinfo=tz)
    panel_day = dt.datetime(2026, 1, 6, 8 if field != "panel trade_date" else 0, tzinfo=tz)
    panel = pa.table({"trade_date": [panel_day], "code": ["000001"], "score": [1.0], "dx": [0.1]})
    if field == "duplicate":
        panel = pa.concat_tables([panel, panel])
    schedule = pa.table({"trade_date": [decision], "period_end": [end]})
    args, output = rank_command(tmp_path, panel, schedule, 1)
    if field:
        with pytest.raises(ValueError, match=field):
            run_rank_backtest(panel, schedule, top_n=1)
        assert_rank_error(args, field, capsys)
        assert not output.exists()
    else:
        request.getfixturevalue("require_atomic_publication")
        main(args)
        expected, _ = run_rank_backtest(panel, schedule, top_n=1)
        assert pq.read_table(output / "returns.parquet").equals(expected)
        assert (
            expected["trade_date"].type == expected["period_end"].type == pa.timestamp("us", "UTC")
        )
        assert expected["trade_date"][0].as_py() == decision.astimezone(dt.timezone.utc)


def test_rank_python_input_validation_and_arrow_boundaries(rank_inputs):
    from alphamind.api import run_rank_backtest

    panel, schedule = rank_inputs
    for top_n in (False, 0, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            run_rank_backtest(panel, schedule, top_n=top_n)
    for invalid_panel, invalid_schedule, message in [
        (panel.drop(["score"]), schedule, "score"),
        (panel, schedule.slice(0, 0), "empty"),
        (
            panel,
            schedule.set_column(1, "period_end", pa.array(["2026-01-09", "2026-01-08"])),
            "next trade_date",
        ),
        (panel.slice(0, 1), schedule, "no rows.*2026-01-06"),
        (panel.slice(0, 2), schedule, "finite scores.*2026-01-06"),
        (panel, pa.concat_tables([schedule, schedule]), "duplicate key"),
    ]:
        with pytest.raises(ValueError, match=message):
            run_rank_backtest(invalid_panel, invalid_schedule, top_n=2)
    with pytest.raises(TypeError, match="Arrow tabular data"):
        run_rank_backtest({}, schedule, top_n=2)

    class Provider:
        def to_pyarrow(self):
            return schedule.take([1, 0])

    expected = run_rank_backtest(panel, schedule, top_n=2)
    from_reader = run_rank_backtest(panel.take([3, 2, 1, 0]).to_reader(), Provider(), top_n=2)
    from_batches = run_rank_backtest(panel.to_batches()[0], schedule.to_batches()[0], top_n=2)
    for result in (from_reader, from_batches):
        assert all(table.equals(original) for table, original in zip(result, expected))
    dates = pa.timestamp("us", "UTC")
    assert expected[0].schema == pa.schema(
        [
            ("trade_date", dates),
            ("period_end", dates),
            ("return", pa.float64()),
            ("turn_over", pa.float64()),
        ]
    )
    assert expected[1].schema == pa.schema(
        [("trade_date", dates), ("code", pa.string()), ("weight", pa.float64())]
    )
    assert expected[1]["code"].to_pylist() == ["000001", "000002"] * 2


@pytest.mark.parametrize("boundary", ["write", "publish", "unsupported"])
def test_backtest_parquet_staging_failure(tmp_path, rank_inputs, monkeypatch, capsys, boundary):
    from alphamind.bin import cli

    args, output = rank_command(tmp_path, *rank_inputs, 1)
    write_parquet = cli.write_parquet
    publish_calls = []

    def write(table, path):
        assert path.parent.parent == output.parent and not output.exists()
        if boundary == "write" and path.name == "returns.parquet":
            assert (path.parent / "positions.parquet").is_file()
            path.write_bytes(b"partial bytes")
            raise OSError("injected write failure")
        write_parquet(table, path)

    def publish(stage, destination):
        assert set(path.name for path in stage.iterdir()) == {
            "positions.parquet",
            "returns.parquet",
        }
        assert not destination.exists()
        publish_calls.append(destination)
        raise OSError("injected publish failure")

    class RenameAt:
        def __call__(self, *args):
            import errno

            cli.ctypes.set_errno(errno.EOPNOTSUPP)
            return -1

    if boundary == "unsupported":
        from types import SimpleNamespace

        monkeypatch.setattr(
            cli.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(renameat2=RenameAt())
        )
        with monkeypatch.context() as patch:

            def unexpected_rename(*args, **kwargs):
                pytest.fail("replacing rename must not be called")

            patch.setattr(cli.os, "rename", unexpected_rename)
            patch.setattr(cli.os, "replace", unexpected_rename)
            assert_rank_error(
                args, f"Atomic no-replace publication is unavailable for {output}", capsys
            )
    else:
        monkeypatch.setattr(cli, "write_parquet", write)
        monkeypatch.setattr(cli, "_publish_directory", publish)
        message = "write returns.parquet" if boundary == "write" else "publish output"
        assert_rank_error(args, message, capsys)
        assert len(publish_calls) == (1 if boundary == "publish" else 0)
    assert not output.exists()
    assert not list(tmp_path.glob(".alphamind-rank-*"))


@pytest.mark.parametrize("when", ["initially-empty", "initially-populated", "during-publication"])
def test_backtest_parquet_preserves_existing_destination(
    tmp_path, rank_inputs, monkeypatch, capsys, when, request
):
    from alphamind.bin import cli

    args, output = rank_command(tmp_path, *rank_inputs, 1)
    inode = None

    def create():
        nonlocal inode
        output.mkdir()
        if when == "initially-populated":
            (output / "sentinel").write_bytes(b"keep")
        inode = output.stat().st_ino

    if when == "during-publication":
        request.getfixturevalue("require_atomic_publication")
        real_publish = cli._publish_directory

        def publish(stage, destination):
            create()
            real_publish(stage, destination)

        monkeypatch.setattr(cli, "_publish_directory", publish)
    else:
        create()
        monkeypatch.setattr(
            cli, "write_parquet", lambda *_: pytest.fail("unexpected staging write")
        )

    assert_rank_error(args, "Output already exists", capsys)
    assert output.stat().st_ino == inode
    if when == "initially-populated":
        assert {entry.name for entry in output.iterdir()} == {"sentinel"}
        assert (output / "sentinel").read_bytes() == b"keep"
    else:
        assert not list(output.iterdir())
    assert not list(tmp_path.glob(".alphamind-rank-*"))


@pytest.mark.usefixtures("require_atomic_publication")
def test_backtest_parquet_concurrent_cli_writes_publish_one_result(
    tmp_path, rank_inputs, monkeypatch, capsys
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from alphamind.api import run_rank_backtest
    from alphamind.bin import cli

    output = tmp_path / "result"
    panel, schedule = rank_inputs
    other_panel = panel.set_column(2, "score", pa.array([0.0, 2.0, 0.0, 3.0]))
    other_panel = other_panel.set_column(3, "dx", pa.array([0.4] * panel.num_rows))
    cases = [panel, other_panel]
    args = [
        rank_command(tmp_path / str(index), case, schedule, 1, output=output)[0]
        for index, case in enumerate(cases)
    ]
    expected = [run_rank_backtest(case, schedule, top_n=1) for case in cases]

    ready = Barrier(2)
    real_publish = cli._publish_directory

    def publish(stage, destination):
        assert not destination.exists()
        ready.wait(timeout=10)
        real_publish(stage, destination)

    def run(args):
        try:
            main(args)
        except SystemExit as exc:
            return exc.code
        return 0

    monkeypatch.setattr(cli, "_publish_directory", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        exit_codes = list(pool.map(run, args))

    assert sorted(exit_codes) == [0, 1]
    assert "Output already exists" in capsys.readouterr().err
    winner_returns, winner_positions = expected[exit_codes.index(0)]
    assert {path.name for path in output.iterdir()} == {"returns.parquet", "positions.parquet"}
    assert pq.read_table(output / "returns.parquet").equals(winner_returns)
    assert pq.read_table(output / "positions.parquet").equals(winner_positions)
    assert not list(tmp_path.glob(".alphamind-rank-*"))


def test_backtest_parquet_cli_syntax_error(capsys):
    with pytest.raises(SystemExit) as failure:
        main(["backtest-parquet"])
    assert failure.value.code == 2
    assert "--panel" in capsys.readouterr().err


@pytest.mark.parametrize(
    "field", ["panel trade_date", "schedule trade_date", "schedule period_end"]
)
def test_backtest_parquet_rejects_out_of_range_dates(tmp_path, capsys, field):
    from datetime import date

    from alphamind.api import run_rank_backtest

    panel = pa.table({"trade_date": ["2026-01-06"], "code": ["A"], "score": [1.0], "dx": [0.1]})
    schedule = pa.table({"trade_date": ["2026-01-06"], "period_end": ["2026-01-07"]})
    if field == "panel trade_date":
        panel = panel.set_column(0, "trade_date", pa.array(["0000-01-01"]))
    elif field == "schedule trade_date":
        schedule = schedule.set_column(0, "trade_date", pa.array(["0000-01-01"]))
    else:
        beyond_python = (date.max - date(1970, 1, 1)).days + 1
        schedule = schedule.set_column(1, "period_end", pa.array([beyond_python], type=pa.date32()))
    with pytest.raises(ValueError, match=f"{field}.*out of range"):
        run_rank_backtest(panel, schedule, top_n=1)
    args, output = rank_command(tmp_path, panel, schedule, 1)
    assert_rank_error(args, f"{field} date is out of range", capsys)
    assert not output.exists()

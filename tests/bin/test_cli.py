import logging
import math
import shutil
import subprocess

import numpy as np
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


def rank_command(directory, panel, schedule, top_n, *, output=None, bps=None):
    directory.mkdir(exist_ok=True)
    panel_path = directory / "panel.parquet"
    schedule_path = directory / "schedule.parquet"
    pq.write_table(panel, panel_path)
    pq.write_table(schedule, schedule_path)
    output = output if output is not None else directory / "result"
    args = [
        "backtest-parquet",
        "--panel",
        str(panel_path),
        "--schedule",
        str(schedule_path),
        "--top-n",
        str(top_n),
        "--output",
        str(output),
    ]
    if bps is not None:
        args.extend(["--transaction-cost-bps", str(bps)])
    return args, output


@pytest.fixture
def fee_inputs():
    first, second, end = "2026-12-07", "2026-12-08", "2026-12-09"
    panel = pa.table(
        {
            "trade_date": [first, first, second, second],
            "code": ["A", "B"] * 2,
            "score": [2, 1, 1, 2],
            "dx": [0.0] * 4,
        }
    )
    schedule = pa.table({"trade_date": [first, second], "period_end": [second, end]})
    return panel, schedule


def single_period(dx):
    panel = pa.table({"trade_date": ["2026-12-07"], "code": ["A"], "score": [1], "dx": [dx]})
    schedule = pa.table({"trade_date": ["2026-12-07"], "period_end": ["2026-12-08"]})
    return panel, schedule


def assert_installed_rank_result(args, output, returns, positions):
    result = subprocess.run([shutil.which("alphamind"), *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert {p.name for p in output.iterdir()} == {"positions.parquet", "returns.parquet"}
    assert pq.read_table(output / "returns.parquet").equals(returns)
    assert pq.read_table(output / "positions.parquet").equals(positions)
    assert not list(output.parent.glob(".alphamind-rank-*"))


@pytest.mark.parametrize("bps", [None, 0, 10])
def test_rank_transaction_cost_and_holdings(tmp_path, fee_inputs, bps, request):
    from alphamind.api import run_rank_backtest
    from alphamind.strategy import run_rank_backtest as rank

    panel, schedule = fee_inputs
    gross, holdings = rank(panel, schedule, top_n=1)
    returns, positions = run_rank_backtest(
        panel.to_reader(), schedule, top_n=1, transaction_cost_bps=bps
    )
    assert positions.equals(holdings)
    assert positions["code"].to_pylist() == ["A", "B"]
    assert returns["turn_over"].to_pylist() == [1.0, 2.0]
    assert gross.column_names == ["trade_date", "period_end", "return", "turn_over"]
    if bps is None:
        assert returns.equals(gross)
    else:
        assert returns.schema == gross.schema.append(pa.field("gross_return", pa.float64())).append(
            pa.field("transaction_cost", pa.float64())
        )
        assert returns["gross_return"].equals(gross["return"])
        costs = [bps / 10_000, 2 * bps / 10_000]
        assert returns["transaction_cost"].to_pylist() == costs
        net = returns["return"].to_pylist()
        assert net == pytest.approx([math.log1p(-c) for c in costs], rel=0, abs=1e-12)
        assert math.exp(sum(net)) == pytest.approx(0.997002 if bps else 1.0, rel=0, abs=1e-12)

    request.getfixturevalue("require_atomic_publication")
    args, output = rank_command(tmp_path, panel, schedule, 1, bps=bps)
    assert_installed_rank_result(args, output, returns, positions)


@pytest.mark.parametrize(
    "bps, dx, expected",
    [
        (1250, -2.0794415416798357, -38.32972342083419),
        (1250, -2.0794415416798353, -37.08872902780856),
        (10000, 1e-20, -46.051701859880914),
        (10, math.log1p(0.001) - 1e-14, -1.00101e-14),
        (10, math.log1p(0.001) + 1e-14, 1.00100e-14),
        (10, 1000.0, 1000.0),
        (0, -1000.0, -1000.0),
    ],
)
def test_rank_transaction_cost_precision(tmp_path, bps, dx, expected, request):
    from alphamind.api import run_rank_backtest

    panel, schedule = single_period(dx)
    returns, positions = run_rank_backtest(panel, schedule, top_n=1, transaction_cost_bps=bps)
    assert returns["turn_over"].to_pylist() == [1.0]
    assert returns["gross_return"].to_pylist() == [dx]
    assert returns["transaction_cost"].to_pylist() == [bps / 10_000]
    actual = returns["return"][0].as_py()
    assert actual == pytest.approx(expected, rel=0, abs=1e-12)
    assert actual * expected > 0
    if bps == 0:
        assert actual == dx

    request.getfixturevalue("require_atomic_publication")
    args, output = rank_command(tmp_path, panel, schedule, 1, bps=bps)
    assert_installed_rank_result(args, output, returns, positions)


@pytest.mark.parametrize(
    "bps, dx, day",
    [
        (1250, -2.079441541679836, "2026-12-07"),
        (10000, 0.0, "2026-12-07"),
        (10, -1000.0, "2026-12-07"),
        (5000, None, "2026-12-08"),
        (10000, None, "2026-12-07"),
    ],
)
def test_rank_transaction_cost_nonpositive_multiplier(tmp_path, fee_inputs, bps, dx, day):
    from alphamind.api import run_rank_backtest

    panel, schedule = fee_inputs if dx is None else single_period(dx)
    args, output = rank_command(tmp_path, panel, schedule, 1, bps=bps)
    result = subprocess.run([shutil.which("alphamind"), *args], capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert "backtest-parquet: run rank backtest:" in result.stderr
    assert day in result.stderr
    assert not output.exists()
    assert not list(tmp_path.glob(".alphamind-rank-*"))
    with pytest.raises(ValueError, match=day):
        run_rank_backtest(panel, schedule, top_n=1, transaction_cost_bps=bps)


def test_rank_transaction_cost_zero_turnover(rank_inputs):
    from alphamind.api import run_rank_backtest

    returns, _ = run_rank_backtest(*rank_inputs, top_n=2, transaction_cost_bps=10)
    assert returns["turn_over"].to_pylist() == [1.0, 0.0]
    assert returns["transaction_cost"].to_pylist() == [0.001, 0.0]
    assert returns["return"][1] == returns["gross_return"][1]


def test_rank_transaction_cost_uses_actual_turnover():
    from alphamind.api import run_rank_backtest

    panel, schedule = single_period(0.0)
    panel = pa.concat_tables([panel] * 6).set_column(1, "code", pa.array(list("ABCDEF")))
    gross, _ = run_rank_backtest(panel, schedule, top_n=6)
    net, _ = run_rank_backtest(panel, schedule, top_n=6, transaction_cost_bps=10)
    assert net["turn_over"].equals(gross["turn_over"])
    assert net["transaction_cost"][0].as_py() == gross["turn_over"][0].as_py() * 0.001


@pytest.mark.parametrize("bps", [np.int64(10), np.float32(10.5)])
def test_rank_transaction_cost_numpy_rates(fee_inputs, bps):
    from alphamind.api import run_rank_backtest

    returns, _ = run_rank_backtest(*fee_inputs, top_n=1, transaction_cost_bps=bps)
    rate = float(bps) / 10_000
    assert returns["transaction_cost"].to_pylist() == [rate, 2 * rate]


@pytest.mark.parametrize(
    "bps",
    [
        True,
        False,
        "10",
        -1,
        math.nan,
        math.inf,
        -math.inf,
        10**400,
        np.timedelta64(10, "ns"),
        np.timedelta64("NaT", "ns"),
    ],
)
def test_invalid_transaction_cost_bps(fee_inputs, bps):
    from alphamind.api import run_rank_backtest

    with pytest.raises(ValueError, match="transaction_cost_bps"):
        run_rank_backtest(*fee_inputs, top_n=1, transaction_cost_bps=bps)


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf", "abc", None])
def test_invalid_transaction_cost_cli(tmp_path, fee_inputs, value):
    args, output = rank_command(tmp_path, *fee_inputs, 1)
    option = "--transaction-cost-bps"
    args.append(option if value is None else f"{option}={value}")
    result = subprocess.run([shutil.which("alphamind"), *args], capture_output=True, text=True)
    if value in ("abc", None):
        assert result.returncode == 2
        assert "usage:" in result.stderr and option in result.stderr
    else:
        assert result.returncode == 1
        assert "backtest-parquet: run rank backtest:" in result.stderr
        assert "transaction_cost_bps" in result.stderr
    assert not output.exists()
    assert not list(tmp_path.glob(".alphamind-rank-*"))


@pytest.mark.usefixtures("require_atomic_publication")
def test_backtest_parquet_installed_cli_and_settlement(tmp_path, rank_inputs):
    panel, schedule = rank_inputs
    args, output = rank_command(tmp_path, panel, schedule, 1)

    from alphamind.api import run_rank_backtest

    returns, positions = run_rank_backtest(panel, schedule, top_n=1)
    assert_installed_rank_result(args, output, returns, positions)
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


@pytest.mark.parametrize("bps", [None, 10])
@pytest.mark.parametrize("boundary", ["write", "publish", "unsupported"])
def test_backtest_parquet_staging_failure(
    tmp_path, rank_inputs, monkeypatch, capsys, boundary, bps
):
    from alphamind.bin import cli

    args, output = rank_command(tmp_path, *rank_inputs, 1, bps=bps)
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
                args,
                f"publish output: Atomic no-replace publication is unavailable for {output}",
                capsys,
            )
    else:
        monkeypatch.setattr(cli, "write_parquet", write)
        monkeypatch.setattr(cli, "_publish_directory", publish)
        message = "write returns.parquet" if boundary == "write" else "publish output"
        assert_rank_error(args, message, capsys)
        assert len(publish_calls) == (1 if boundary == "publish" else 0)
    assert not output.exists()
    assert not list(tmp_path.glob(".alphamind-rank-*"))


@pytest.mark.parametrize("bps", [None, 10])
@pytest.mark.parametrize("when", ["initially-empty", "initially-populated", "during-publication"])
def test_backtest_parquet_preserves_existing_destination(
    tmp_path, rank_inputs, monkeypatch, capsys, when, request, bps
):
    from alphamind.bin import cli

    args, output = rank_command(tmp_path, *rank_inputs, 1, bps=bps)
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

    stage = "publish output" if when == "during-publication" else "validate output"
    assert_rank_error(args, f"{stage}: Output already exists", capsys)
    assert output.stat().st_ino == inode
    if when == "initially-populated":
        assert {entry.name for entry in output.iterdir()} == {"sentinel"}
        assert (output / "sentinel").read_bytes() == b"keep"
    else:
        assert not list(output.iterdir())
    assert not list(tmp_path.glob(".alphamind-rank-*"))


@pytest.mark.usefixtures("require_atomic_publication")
@pytest.mark.parametrize("bps", [None, 10])
def test_backtest_parquet_concurrent_cli_writes_publish_one_result(
    tmp_path, rank_inputs, monkeypatch, capsys, bps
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
        rank_command(tmp_path / str(index), case, schedule, 1, output=output, bps=bps)[0]
        for index, case in enumerate(cases)
    ]
    expected = [
        run_rank_backtest(case, schedule, top_n=1, transaction_cost_bps=bps) for case in cases
    ]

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
    assert "publish output: Output already exists" in capsys.readouterr().err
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

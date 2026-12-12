# -*- coding: utf-8 -*-
"""
Created on 2017-6-29

@author: cheng.li
"""

import argparse
import ctypes
import errno
import os
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

import pyarrow.parquet as pq
from sqlalchemy import create_engine, make_url

from alphamind.data.arrow import write_parquet
from alphamind.data.dbmodel import models
from alphamind.strategy import run_rank_backtest
from alphamind.utilities import alpha_logger


def initdb(args):
    alpha_logger.info("DB: " + make_url(args.url).render_as_string(hide_password=True))
    engine = create_engine(args.url)
    models.Base.metadata.create_all(engine)
    alpha_logger.info("DB: initialization finished.")


def _publish_directory(stage, destination):
    unavailable = f"Atomic no-replace publication is unavailable for {destination}"
    if not sys.platform.startswith("linux"):
        raise OSError(unavailable)
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise OSError(unavailable) from exc
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    at_fdcwd, rename_noreplace = -100, 1
    if (
        renameat2(
            at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(destination), rename_noreplace
        )
        != 0
    ):
        error = ctypes.get_errno()
        if error in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL, errno.EXDEV):
            raise OSError(unavailable)
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(f"Output already exists: {destination}")
        raise OSError(error, os.strerror(error), destination)


def backtest_parquet(args):
    destination = args.output
    stage_name = "validate output"
    try:
        if os.path.lexists(destination):
            raise FileExistsError(f"Output already exists: {destination}")
        stage_name = "read panel"
        panel = pq.read_table(args.panel)
        stage_name = "read schedule"
        schedule = pq.read_table(args.schedule)
        stage_name = "run rank backtest"
        returns, positions = run_rank_backtest(
            panel, schedule, top_n=args.top_n, transaction_cost_bps=args.transaction_cost_bps
        )
        stage_name = "create staging directory"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".alphamind-rank-", dir=destination.parent
        ) as directory:
            stage = Path(directory)
            stage_name = "write positions.parquet"
            write_parquet(positions, stage / "positions.parquet")
            stage_name = "write returns.parquet"
            write_parquet(returns, stage / "returns.parquet")
            stage_name = "publish output"
            _publish_directory(stage, destination)
    except Exception as exc:
        print(f"backtest-parquet: {stage_name}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


Arg = namedtuple(
    "Arg", ["flags", "help", "action", "default", "nargs", "type", "choices", "metavar", "required"]
)
Arg.__new__.__defaults__ = (None,) * (len(Arg._fields) - 1)


class CLIFactory(object):
    args = {
        "url": Arg(("-u", "--url"), help="set the url for the db", type=str),
        "panel": Arg(
            ("--panel",),
            help="Parquet file of scores and forward returns",
            type=Path,
            required=True,
        ),
        "schedule": Arg(
            ("--schedule",),
            help="Parquet file of decision and period-end dates",
            type=Path,
            required=True,
        ),
        "top_n": Arg(
            ("--top-n",),
            help="number of equally weighted holdings per decision",
            type=int,
            required=True,
        ),
        "transaction_cost_bps": Arg(
            ("--transaction-cost-bps",),
            help="charge basis points per unit of target turnover and report net returns",
            type=float,
            metavar="FLOAT",
        ),
        "output": Arg(
            ("--output",), help="new directory for returns and positions", type=Path, required=True
        ),
    }

    subparsers_dict = {
        "initdb": {"func": initdb, "help": "Initialize the metadata database", "args": ("url",)},
        "backtest-parquet": {
            "func": backtest_parquet,
            "help": "Run an equal-weight rank backtest",
            "args": ("panel", "schedule", "top_n", "transaction_cost_bps", "output"),
        },
    }

    @classmethod
    def get_parser(cls):
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(help="sub-command help", dest="subcommand")
        subparsers.required = True

        for subcommand, sub in cls.subparsers_dict.items():
            sp = subparsers.add_parser(subcommand, help=sub["help"])
            for arg in sub["args"]:
                arg = cls.args[arg]
                kwargs = {
                    f: getattr(arg, f) for f in arg._fields if f != "flags" and getattr(arg, f)
                }
                sp.add_argument(*arg.flags, **kwargs)
            sp.set_defaults(func=sub["func"])
        return parser


def get_parser():
    return CLIFactory.get_parser()


def main(argv=None):
    args = get_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

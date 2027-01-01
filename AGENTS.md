# Alpha-Mind repository guidance

Alpha-Mind is an Arrow-native Python library for multi-factor research and
portfolio construction. It uses a `src/` layout and supports Python 3.9–3.14.
Use [Development](docs/development.md) for the maintained environment, CI, and
release commands. Use the [API reference](docs/api-reference.md) to find public
entry points and inspect source and tests for their actual contracts.

## Architecture

| Area | Source | Main responsibility |
| --- | --- | --- |
| Arrow and data access | `src/alphamind/data/` | Arrow conversion and file I/O, preprocessing, trading calendars through dal-python, ConnectorX reads and SQLAlchemy repository operations |
| Factor expressions | `src/alphamind/formula/`, `src/alphamind/data/transformer.py` | Factor expressions and their execution through calc-flow-python |
| Research and attribution | `src/alphamind/analysis/`, `src/alphamind/model/` | Factor analysis, performance and risk attribution, and ML training and inference |
| Portfolio construction | `src/alphamind/portfolio/` | Builders, risk models, constraints, and reusable CVXPY optimizers |
| Backtesting | `src/alphamind/strategy/`, `src/alphamind/execution/`, `src/alphamind/settlement/` | Rebalancing, execution, settlement, and turnover |
| Public and operational entry points | `src/alphamind/api.py`, `src/alphamind/bin/cli.py`, `src/alphamind/benchmarks/runner.py` | Public exports and the `alphamind` and `alphamind-benchmarks` commands |

Keep `pyarrow.Table` as the table protocol between modules. Keep NumPy,
Numba, CVXPY, and estimator inputs at the numerical or model boundary.
Preserve data shape, schema, ordering, null/NaN semantics, and compatibility
with existing callers as specified by the affected interface. Follow
[Python and Arrow conventions](.codex/references/code-style.md) for details.

## Local verification

Run commands from the repository root. Select checks for the touched behavior.

```bash
uv sync --frozen --group dev
uv run --frozen pytest tests/test_documentation.py -q
uv run --frozen ruff check .
uv run --frozen ruff format --check .
```

Use the [testing guide](.codex/references/testing.md) to pick a pytest target
and decide when the Parquet demo, notebooks, or installed wheel need a check.
CI runs the Python matrix, MySQL, PostgreSQL, and ClickHouse integration
tests, notebooks, and packaging checks. The [90% coverage gate](docs/development.md#coverage-gate)
combines statements and branches. Record skipped checks and the reason
when they affect confidence. Use the
[performance guide](.codex/references/performance.md) for measured changes.

## Specialist team

The [team roster and workflow](.codex/README.md) describes the ten `am-*`
roles and when to use them. Use `am-orchestrator` for multi-stage work or
choose a specialist for a focused task. Delegate only when the user authorizes
agent execution. Otherwise read the matching contract and apply it in the
current session. The Codex TOMLs are canonical for role names, descriptions,
and instructions. Keep the corresponding Claude Markdown bodies in sync.

## Working agreements

- Inspect the worktree before editing and preserve existing changes. Use
  separate worktrees when concurrent edits or overlapping changes require
  isolation. Give each file or artifact one writer at a time.
- For behavior changes with a new regression test, confirm the test fails
  for the expected reason before implementing the fix. Reuse existing
  coverage when it already catches the regression.
- Write published docs in English. Keep examples, the API reference, the
  Parquet demo, and notebooks aligned with the behavior they demonstrate.
- Follow the [Git and PR workflow](.codex/references/git-pr.md) for authorized
  delivery. The base branch is `master`. Pushing, publishing a review,
  changing a PR, and merging require authorization for the respective action.

# Alpha-Mind verification

Use the [development guide](../../docs/development.md) for environment setup
and complete CI, coverage, notebook, and installed-package commands.

## Select the check

| Changed surface | Starting command |
| --- | --- |
| Arrow conversions and file boundaries | `uv run --frozen pytest tests/data/test_arrow.py tests/data/test_arrow_boundaries.py -q` |
| Formula and factor execution | `uv run --frozen pytest tests/formula tests/data/test_transformer.py -q` |
| Data engines and repositories | `uv run --frozen pytest tests/data/engines -q` |
| Risk, portfolio constraints, and optimization | `uv run --frozen pytest tests/portfolio -q` |
| Execution, settlement, or backtesting | `uv run --frozen pytest tests/execution tests/settlement tests/strategy -q` |
| Public exports and CLI behavior | `uv run --frozen pytest tests/test_api.py tests/bin/test_cli.py -q` |
| Published Markdown or the full research flow | `uv run --frozen pytest tests/test_documentation.py tests/examples/test_parquet_demo.py -q` |
| Benchmark runner or workload contract | `uv run --frozen pytest tests/benchmarks -q` |
| Packaging or release workflow | `uv run --frozen pytest tests/test_release_pipeline.py -q` and the installed-artifact commands in [Development](../../docs/development.md) |

Narrow an entry to the affected file or test, then expand to direct consumers
when a boundary changes. If notebooks are affected, execute the changed
notebooks through [the notebook runner](../../scripts/execute_notebooks.py).
For full coverage use `uv run --frozen pytest --cov=alphamind --cov-report=term-missing`.
The coverage configuration enables branches and sets the minimum to 90%.

See [Database integration tests](../../docs/development.md#database-integration-tests)
for the MySQL, PostgreSQL, and ClickHouse connection variables and commands.
Use controlled services when reproducing a backend issue. Report service skips
and preserve the distinction between real-service coverage and SQLite or
synthetic checks.

## Write a regression test

- Use the nearest pytest module and exercise the public entry point that
  exposes the behavior. Use deterministic small Arrow tables or arrays, fixed
  dates and seeds, and `tmp_path` for generated files. Unit tests should run
  without external data or services.
- For Arrow results, assert field types, keys, row order, and values when
  they are part of the contract. For numerical results, assert the expected
  value or invariant using a tolerance justified by the algorithm. For
  optimization, include applicable feasibility, constraints, and status.
- Cover affected boundaries such as empty inputs, nulls/NaNs, invalid or
  duplicate keys, missing dates, infeasible constraints, and repeat calls.
  Compare with a small independently computed expectation when practical.
- When adding a test for changed behavior, confirm it fails for the expected
  reason before the fix and passes afterward. Report the exact command,
  observed results, and relevant skips or service requirements.

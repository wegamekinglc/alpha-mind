# Python and Arrow conventions

## Code shape

- Follow the Python 3.9 target and Ruff settings in
  [pyproject.toml](../../pyproject.toml). Use postponed annotations when needed
  and check compatibility for runtime-evaluated types and APIs.
- Use pure functions for deterministic transforms and keep mutable state
  inside the instance, connection, solver, or execution lifecycle that owns it.
  Treat caller-owned arrays, collections, and configuration as read-only.
- Reuse nearby public operations and data helpers. Add an abstraction when
  multiple callers share a contract or an owned lifecycle calls for it.
  Prefer a short comment for a local numerical or compatibility constraint.

## Data contracts

- Reuse `alphamind.data.arrow` for conversions and key alignment. Preserve
  the accepted table, batch, reader, or `to_pyarrow()` boundary of the function
  being edited. Keep Arrow columnar operations as the normal path and convert
  selected columns at a NumPy, Numba, CVXPY, or estimator boundary.
- Preserve business keys and alignment, especially `trade_date` and the
  entity column, usually `code`. Check ordering, tie and duplicate handling,
  date/timestamp types, nullability, and distinct null and NaN policies.
  For Transformer outputs, use keys from the same cleaned and sorted input.
  See [factor expressions](../../docs/factor-expressions.md).
- Reuse the existing calc-flow expression and dal-python calendar integration.
  Check grouping, lookback, incomplete windows, and the point in time at
  which factor, universe, or risk data becomes available.
- Keep ConnectorX reads and SQLAlchemy repository writes within their
  existing boundaries. Preserve parameter binding, transaction ownership,
  and backend behavior. See [database documentation](../../docs/databases.md).

## Numerical and public contracts

- Check shapes, units, objective signs, tolerances, and key order when joining
  signals, exposures, constraints, benchmarks, and holdings. Preserve solver
  statuses and distinguish changes to CVXPY model structure from updates to
  DPP parameters. See [portfolio construction](../../docs/portfolio-construction.md).
- Check the normal imports and consumers in `alphamind.api`, per-module
  exports, CLI calls, and any saved formula, model, or strategy representations
  touched by the change. Keep existing defaults and error behavior unless
  the requested contract changes them.

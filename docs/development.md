# Development, Testing, and Coverage

## Environment

```bash
uv sync --frozen --group dev
```

The project uses a `src/alphamind` layout, Hatchling builds, and a uv lockfile. The minimum supported version is Python 3.9, and CI covers Python 3.9–3.14.

## Ruff

```bash
uv run ruff check .
uv run ruff format --check .
```

Fix safely addressable issues and format automatically with:

```bash
uv run ruff check . --fix
uv run ruff format .
```

Ruff is configured in `pyproject.toml` with a line length of 100, Python 3.9 target syntax, import sorting, and the E4, E7, E9, F, and I rules. Both checks must pass before submission.

## pytest

```bash
uv run pytest -q
```

Run specific functionality with:

```bash
uv run pytest tests/data -q
uv run pytest tests/portfolio -q
uv run pytest tests/examples/test_parquet_demo.py -q
```

The test directory is organized by feature, and integration tests use `@pytest.mark.integration`. Unit tests must not depend on external network data; file examples should use temporary directories.

## Coverage gate

```bash
uv run pytest \
  --cov=alphamind \
  --cov-report=term-missing \
  --cov-report=xml \
  --cov-report=html
```

The [coverage configuration](../pyproject.toml) enables branch measurement
and sets `fail_under = 90`. The gate applies to the **total** percentage.
Coverage.py divides the number of executed statements and branches by the
total number of statements and branches. The command writes HTML reports
to `htmlcov/` and XML to `coverage.xml`. Keep these local artifacts out of Git.

Improve coverage by testing real behavior, error boundaries, and cross-backend differences rather than accumulating lines through assertion-free calls. The Parquet demo's end-to-end pytest actually executes the command and checks optimized weights, backtest row counts, and attribution schemas.

## Database integration tests

```bash
export ALPHAMIND_MYSQL_URI='mysql+pymysql://root:root@127.0.0.1:3306/alpha'
export ALPHAMIND_POSTGRES_URI='postgresql+psycopg2://alpha:alpha@127.0.0.1:5432/alpha'
uv run pytest tests/data/engines -q
```

To include ClickHouse intraday tests, enable the extra and set a ClickHouse HTTP or HTTPS test connection. See [ClickHouse setup](databases.md#clickhouse).

```bash
export ALPHAMIND_CLICKHOUSE_URI='http://alpha:alpha@localhost:8123/alpha'
uv run --frozen --extra clickhouse pytest tests/data/engines -q
```

Real-service tests are skipped when URI variables are unset. SQLite file-database tests still cover principal query and repository behavior. CI runs service integration tests against MySQL 8.4, PostgreSQL 16, and ClickHouse 25.8.

## CI

`.github/workflows/ci.yml` contains:

1. **Quality**: Ruff lint and format checks on Python 3.13.
2. **Test** runs a Python 3.9–3.14 matrix with MySQL, PostgreSQL, and ClickHouse services. Python 3.13 generates the branch-coverage report.
3. **Notebooks**: executes all notebooks on Python 3.13 with a Jupyter kernel.
4. **Package**: builds the wheel and source distribution, installs the wheel in an isolated environment, and checks imports and both CLIs.

Pushes to master and pull requests trigger the workflow. Concurrency groups cancel obsolete runs on the same branch or pull request.

## Notebooks

All 27 notebooks use deterministic local data and the current Arrow API. Install execution dependencies and run them one by one with:

```bash
uv sync --frozen --group dev --extra notebooks
uv run --frozen --extra notebooks python scripts/execute_notebooks.py
```

The CI Notebooks job executes every code cell on Python 3.13 using a real Jupyter kernel. When changing a public API, update the notebooks and run this command.

## Build and installation checks

```bash
uv build
UV_PROJECT_ENVIRONMENT=.package-venv uv sync --frozen --no-group dev
uv pip install --python .package-venv/bin/python --no-deps --force-reinstall dist/*.whl
.package-venv/bin/python -c "import alphamind; import alphamind.api"
.package-venv/bin/alphamind --help
.package-venv/bin/alphamind-benchmarks --help
```

Clean up local builds and temporary virtual environments afterward; do not commit generated artifacts.

## Documentation contributions

- Write all documentation in English using Markdown, with principal pages under `docs/`.
- Give each feature a separate page and link it from both `docs/README.md` and the root README.
- Examples must match the current public API; avoid copying obsolete pandas or Finance-Python usage from old notebooks.
- When changing workflow behavior, update the corresponding feature page, Parquet demo, and tests together.
- Use relative links so both GitHub rendering and local reading work.

## PyPI releases

`.github/workflows/release.yml` builds the pure-Python wheel and source distribution on Python 3.13. It tests the installed wheel on Python 3.9–3.14 and installs the source distribution on Python 3.14 before publication. A manual **PyPI release** workflow dispatch performs the build, validation, and installation tests without publishing.

The release process follows the DAL and Calc Flow pipelines: annotated-tag provenance, a master-head check, PyPI version-availability validation, distribution metadata checks, SHA-256 manifests, installed-artifact tests, and OIDC Trusted Publishing. Every third-party GitHub Action is pinned to a full commit SHA. Releases use calendar versions in `YYYY.M.D` form, consistent with dal-python and calc-flow-python. A same-day corrective release appends a numeric suffix, for example `2026.11.27.1`.

One-time setup:

1. Configure a PyPI trusted publisher for project `alpha-mind`, owner `wegamekinglc`, repository `alpha-mind`, workflow `release.yml`, and environment `pypi`.
2. Create a GitHub environment named `pypi` and add any required reviewers. Do not store a PyPI API token in the repository.
3. Ensure the PyPI project exists or that the configured publisher is authorized for its initial upload.

For each release:

1. Set `project.version` in `pyproject.toml` and `__version__` in `src/alphamind/__init__.py` to the same final version (`X.Y.Z` or `X.Y.Z.N`). Run `uv lock` to update the project version in `uv.lock`.
2. Run the full tests and validate a local build:

   ```bash
   uv run pytest -q
   uv build --clear --no-create-gitignore --out-dir dist
   uv run python scripts/verify_release.py --dist-dir dist
   ```

3. After merging and pushing the release, verify that your clean checkout is at the current remote `master` head. Create an annotated tag there using the validated version.

   ```bash
   version=$(uv run --frozen python scripts/verify_release.py --version-only) &&
     git tag -a "alpha-mind-v$version" HEAD -m "alpha-mind $version" &&
     git push origin "refs/tags/alpha-mind-v$version"
   ```

4. Watch the **PyPI release** workflow. The tag job publishes only after all validation and installation tests pass.

PyPI artifacts are immutable. Never move or reuse a release tag; increment the version and create a new release instead.

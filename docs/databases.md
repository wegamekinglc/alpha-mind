# Database Engines

The MySQL and PostgreSQL engines use ConnectorX for Arrow reads and SQLAlchemy for models, DDL, query compilation, and writes. The ClickHouse engine uses ClickHouse Connect to store and read intraday bars and target weights. Tabular results use `pyarrow.Table`. Some methods return a list, tuple, or dictionary as described below.

## Selecting a backend

### MySQL and PostgreSQL

Choose the engine for your backend. The factor examples use a populated
`factor_momentum` table containing `EMA5D`. MySQL includes this table in
its models. PostgreSQL reflects it from the database when constructing the
engine, so create it before running the factor examples. For basic queries
without this table, pass `factor_tables=[]` to ignore `FACTOR_TABLES`.
Omitting the argument makes the engine read that environment variable
and can raise `NoSuchTableError` if it names a missing table.

```python
from alphamind.data.engines.sqlengine.mysql import SqlEngine as MySQLEngine
from alphamind.data.engines.sqlengine.postgres import SqlEngine as PostgresEngine

mysql_url = "mysql+pymysql://user:password@localhost:3306/alpha"
postgres_url = "postgresql+psycopg2://user:password@localhost:5432/alpha"

mysql = MySQLEngine(mysql_url, factor_tables=["factor_momentum"])
postgres = PostgresEngine(postgres_url, factor_tables=["factor_momentum"])
```

`alphamind.data.engines.sqlengine.SqlEngine` defaults to PostgreSQL. Set `DB_VENDOR=mysql` before starting Python to select MySQL for that import. The backend-specific imports select the backend directly. Engines support context management and release their connection pools on exit:

```python
with PostgresEngine(postgres_url, factor_tables=[]) as engine:
    meta = engine.fetch_factors_meta()
```

Inject connection strings through secure configuration or secret management; never commit them to the repository.

### ClickHouse

Install the optional dependency and set a ClickHouse Connect HTTP or HTTPS DSN. Use the path of the DSN to name an existing database.

```bash
uv sync --frozen --extra clickhouse
export ALPHAMIND_CLICKHOUSE_URI='http://alpha:alpha@localhost:8123/alpha'
```

```python
import os

from alphamind.data.engines.sqlengine.clickhouse import SqlEngine as ClickHouseEngine

with ClickHouseEngine(os.environ["ALPHAMIND_CLICKHOUSE_URI"]) as engine:
    engine.create_intraday_tables()
```

The ClickHouse engine provides the intraday storage and replay methods below. The daily market, factor, risk, and ORM interfaces described here belong to the MySQL and PostgreSQL engines.

## Data models

MySQL models are located in `alphamind.data.dbmodel.models.mysql`, and PostgreSQL models in `...models.postgres`. Principal entities include:

| Domain | Models |
| --- | --- |
| Security and index market data | `Market`, `IndexMarket` |
| Intraday market bars and portfolio targets | `IntradayBar`, `IntradayTarget` |
| Index constituents and weights | `IndexComponent`; MySQL also has `IndexWeight` |
| Universes | `Universe` |
| Industries | `Industry` maps to `industry` in PostgreSQL and `sw_industry_daily` in MySQL |
| Factor and risk metadata | `FactorMaster`, `RiskMaster` |
| Risk exposures | `RiskExposure` |
| Factor covariance | `RiskCovDay`, `RiskCovShort`, `RiskCovLong` |
| Idiosyncratic risk | `SpecificRiskDay`, `SpecificRiskShort`, `SpecificRiskLong` |
| Securities and trading halts | `SecurityMaster`, `HaltList` |
| Risk and idiosyncratic returns | `RiskReturn`, `SpecificReturn` |
| MySQL extended factors | `FactorMomentum`, `FactorValuationEstimation`, `FactorVolatilityValue` |

PostgreSQL market-data `chgPct` values use decimal returns and MySQL uses
percentages. The engines account for these units when generating log returns.
PostgreSQL filters industry rows by `category` (`sw`, `sw_adj`, `zz`, `dx` or
`zjh`). The MySQL mapping reads the Shenwan table directly and ignores
`category`. Both engines use `level` to select the classification columns.

## Initializing schemas

Use the selected backend's `Base` explicitly:

```python
from alphamind.data.dbmodel.models.postgres import Base
from alphamind.data.engines.sqlengine.repository import ArrowSQLRepository

repository = ArrowSQLRepository(db_url=postgres_url)
repository.create_all(Base)
```

The CLI also provides an initialization command. Set `DB_VENDOR` for the schema you want to initialize. The CLI uses PostgreSQL models when the variable is unset.

```bash
DB_VENDOR=mysql uv run alphamind initdb --url "$ALPHAMIND_MYSQL_URI"
DB_VENDOR=postgres uv run alphamind initdb --url "$ALPHAMIND_POSTGRES_URI"
```

Run initialization only against an empty target database. Review the DDL and migration strategy before using an existing production database.

## Arrow repository reads and writes

```python
import pyarrow as pa
from alphamind.data.dbmodel.models.postgres import FactorMaster

rows = pa.table(
    {
        "factor": ["demo_momentum"],
        "source": ["research"],
        "alias": ["demo_momentum"],
        "description": ["Synthetic example"],
    }
)
repository.write(FactorMaster, rows, mode="append", batch_size=1000)
loaded = repository.read(FactorMaster, columns=["factor", "source", "alias"])
```

Write modes:

- `append`: insert records; primary-key conflicts are reported by the database.
- `upsert`: update non-primary-key columns using the primary key or a matching unique index.
- `replace`: delete the entire table before inserting; use only for an explicitly authorized full rebuild.

`write` returns the record count, or 0 for an empty table. The repository also accepts a SQLAlchemy `Table` or a table-name string. `read` always returns Arrow through ConnectorX.

## Intraday bar and target storage

Use the backend-specific `SqlEngine` for each database. `engine.create_intraday_tables()` creates the two intraday tables in the selected database and can be called again when they already exist. In MySQL and PostgreSQL, both models also belong to the corresponding `Base` used by `initdb`. In ClickHouse, the tables use `ReplacingMergeTree` with the same logical keys as the MySQL and PostgreSQL tables.

| MySQL and PostgreSQL model | Table | Key columns | Value columns |
| --- | --- | --- | --- |
| `IntradayBar` | `intraday_bar` | `bar_set_id`, `timestamp_ns`, `code` | `open`, `close` |
| `IntradayTarget` | `intraday_target` | `bar_set_id`, `strategy_id`, `timestamp_ns`, `code` | `weight` |

Each `bar_set_id` identifies one source and bar grid, such as one-minute or five-minute bars. Each `strategy_id` identifies a series of target snapshots for that grid. Both IDs are positive signed 64-bit integers. Using separate bar sets keeps timestamps from different bar grids out of the same execution timeline.

Use the `timestamp` column with a timezone-aware Arrow type when writing data. The engines store UTC epoch nanoseconds in `timestamp_ns` as `BIGINT` in MySQL and PostgreSQL and `Int64` in ClickHouse. Reads restore `timestamp[ns, tz=UTC]`. ClickHouse stores prices and weights as `Float64` and codes as `String`. MySQL stores codes as UTF-8 bytes in `VARBINARY(256)` to preserve exact case and trailing spaces regardless of the database collation. All three engines accept and return case-sensitive Arrow strings for codes, limited to 64 characters with NUL excluded.

To load samples from Parquet, call `read_parquet` and pass the resulting Arrow tables to the write methods. The required columns are `timestamp`, `code`, `open`, and `close` for bars and `timestamp`, `code`, and `weight` for targets. Preserve the timestamp timezone when writing the Parquet inputs. See [Intraday bar backtesting](strategy-backtesting.md#intraday-bar-backtesting).

| Method | Behavior |
| --- | --- |
| `write_intraday_bars(bars, *, bar_set_id=1, mode=..., batch_size=...)` | Write timestamped opening and closing prices and return the input row count. |
| `write_intraday_targets(targets, *, strategy_id, bar_set_id=1, mode=..., batch_size=...)` | Write timestamped target weights and return the input row count. |
| `fetch_intraday_bars(start, end, *, bar_set_id=1)` | Return the selected Arrow bars ordered by timestamp and code. |
| `fetch_intraday_targets(start, end, *, strategy_id, bar_set_id=1)` | Return the selected Arrow targets ordered by timestamp and code. |
| `fetch_intraday_data(start, end, *, strategy_id, bar_set_id=1)` | Return the selected `(bars, targets)` as Arrow tables. |

MySQL and PostgreSQL use `mode="append"` by default and also accept `mode="upsert"`. Their default batch size is 1,000 rows. ClickHouse uses `mode="upsert"` for all writes and defaults to batches of 100,000 rows. Its reads use `FINAL` to select the row from the latest inserted part for each key, even before background merges finish. [ClickHouse ReplacingMergeTree documentation](https://clickhouse.com/docs/reference/engines/table-engines/mergetree-family/replacingmergetree)

The combined read uses one SQL statement on each backend. ClickHouse commits each insert batch independently. If a batch fails, earlier batches stay visible. A replay can observe bars and targets from different updates while ingestion is running. Complete both loads before replaying a new data version.

Upsert replaces rows at matching keys and preserves other rows at the same timestamp. Write revised targets under a new `strategy_id` when the revision omits a code previously present in the snapshot. Reads include both endpoints and accept timezone-aware Python `datetime` values or timezone-aware Arrow timestamp scalars. Empty reads return Arrow tables with the usual schemas.

Use `run_sql_intraday_backtest` to fetch both tables and replay them. See [Intraday backtesting from databases](strategy-backtesting.md#intraday-backtesting-from-databases).

## Factor and market-data queries

The next three examples share the `postgres` engine from
[Selecting a backend](#mysql-and-postgresql). Use midnight `datetime` values
for the PostgreSQL model's trading timestamps. Supply enough earlier rows
for the rolling mean and later rows for the forward returns.

```python
from datetime import datetime

from alphamind.data.engines.universe import Universe
from alphamind.formula import MA, SHIFT, CSRank

universe = Universe("hs300")
ref_date = datetime(2026, 1, 6)
codes = postgres.fetch_codes(ref_date, universe)
factors = postgres.fetch_factor(
    ref_date,
    {
        "lag": SHIFT("EMA5D", 1),
        "mean_5": MA(5, "EMA5D"),
        "rank": CSRank("EMA5D"),
    },
    codes,
    warm_start=5,
)
returns = postgres.fetch_dx_return(ref_date, codes, horizon=0, offset=0)
```

The engine reads the comma-separated `FACTOR_TABLES` environment variable
when `factor_tables` is omitted. An explicit list takes precedence, including
`[]` for no additional tables. Market and risk-exposure tables are always
available as factor sources. An unresolved expression dependency raises
`ValueError`.

Common queries:

| Method | Result |
| --- | --- |
| `fetch_codes` / `fetch_codes_range` | Universe code list / Arrow panel |
| `fetch_factor` / `fetch_factor_range` | Single-date / date-range factors |
| `fetch_factor_range_forward` | Next-period factor values in the `dx` column |
| `fetch_dx_return*` | Forward logarithmic returns for securities or indices |
| `fetch_industry*` / `fetch_industry_matrix*` | Industry classifications / industry dummy variables |
| `fetch_risk_model*` | Tuple with covariance and exposures, optionally preceded by a risk model or a date-to-model mapping |
| `fetch_benchmark*` | Benchmark constituent weights |
| `fetch_trade_status*` | Tradability status |
| `fetch_data` / `fetch_data_range` | Dictionary of Arrow tables for a research data package |

Range interfaces accept `start_date` and `end_date`, or explicit `dates`. Pass explicit dates in chronological order when fetching returns. The return queries extend the market-data read past the last requested date to fill the forward window. A row is returned only when every required observation is available. See [Return horizons and frequency](calendar.md#return-horizons-and-frequency).

`fetch_factor_range` applies the dated universe at each
[cross-sectional operation](factor-expressions.md#cross-sectional-groups).
Raw lookbacks can use observations before entry within the requested date range.

### Forward return window end dates

```python
labels = postgres.fetch_dx_return_range(
    universe,
    dates=[datetime(2026, 1, 5), ref_date],
    horizon=1,
    offset=1,
    include_label_end_date=True,
)
```

Both MySQL and PostgreSQL return an Arrow table sorted by `(trade_date, code)`.
The default columns are `trade_date`, `code`, and `dx`. The keyword-only flag
adds `label_end_date`, a UTC microsecond timestamp like `trade_date`. Use the
flag for absolute security returns. Combining it with a non-null `benchmark`
raises `ValueError`.

For one decision date and an explicit list of codes, use
`postgres.fetch_dx_return(ref_date, codes, include_label_end_date=True)`.
This adds the same end date to the default `code` and `dx` columns. It also
works for holdings that have left the current universe.

Within each security's market observations, the window starts `offset + 1`
rows after the sample and includes `horizon + 1` rows. The engine sums the log
returns of those rows into `dx` and takes the last row's trading date as
`label_end_date`. A gap in observations, such as a trading suspension, can move
the window end later for one security. Incomplete windows are omitted. The
[training cutoff](machine-learning.md#training-with-completed-return-labels)
uses this date to decide whether the label can enter the training window.

For [purged validation](machine-learning.md#purged-validation), request
`fetch_dx_return_range(..., include_label_window=True)`. Its columns are
`trade_date`, `code`, `dx`, `label_start`, `label_end_date`. The two UTC
timestamps identify the first and last **return observations** in the SQL
window, inclusive. Both flags can be enabled together for absolute returns.
Left-join labels onto dated features to retain prediction rows with incomplete
windows. The label's publication time can be supplied separately in the panel.

## Risk models and data packages

```python
risk, covariance, exposure = postgres.fetch_risk_model(
    ref_date,
    codes,
    risk_model="short",
    model_type="factor",
)
package = postgres.fetch_data(
    ref_date,
    {"rank": CSRank("EMA5D")},
    codes,
    benchmark=300,
    risk_model="short",
    industry="sw_adj",
)
postgres.close()
```

`risk_model` may be `day`, `short`, or `long`. For a single date, `model_type="factor"` returns `(model, covariance, exposure)`. The `FactorRiskModel` uses decimal variances. The two Arrow tables contain the database values.

## Integration tests

```bash
export ALPHAMIND_MYSQL_URI='mysql+pymysql://root:root@127.0.0.1:3306/alpha'
export ALPHAMIND_POSTGRES_URI='postgresql+psycopg2://alpha:alpha@127.0.0.1:5432/alpha'
uv run pytest tests/data/engines -q
```

To include ClickHouse service tests, set its DSN and enable the optional dependency for the test run.

```bash
export ALPHAMIND_CLICKHOUSE_URI='http://alpha:alpha@localhost:8123/alpha'
uv run --frozen --extra clickhouse pytest tests/data/engines -q
```

CI starts MySQL 8.4 and PostgreSQL 16 for connection, DDL, Arrow query, dynamic factor-table, and upsert tests. It also exercises intraday storage and replay on ClickHouse 25.8.

The intraday source parity test runs the same replay with Arrow tables, record batches, batch readers, Parquet, and the configured databases. It checks same-session fills and an overnight position against hand-calculated results.

```bash
uv run --frozen --extra clickhouse pytest tests/data/engines/test_intraday_sql.py -k each_data_source -q
```

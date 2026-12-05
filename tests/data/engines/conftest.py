import os
from urllib.parse import urlsplit
from uuid import uuid4

import pytest


@pytest.fixture
def clickhouse_intraday():
    uri = os.environ.get("ALPHAMIND_CLICKHOUSE_URI")
    if not uri:
        pytest.skip("requires ALPHAMIND_CLICKHOUSE_URI")

    from alphamind.data.engines.sqlengine.clickhouse import SqlEngine

    database = f"intraday_test_{uuid4().hex}"
    with SqlEngine(uri) as admin_engine:
        admin = admin_engine._client
        admin.command(f"CREATE DATABASE {database}")
        try:
            isolated_uri = urlsplit(uri)._replace(path=f"/{database}").geturl()
            with SqlEngine(isolated_uri) as sql:
                yield sql, admin, database
        finally:
            admin.command(f"DROP DATABASE {database} SYNC")

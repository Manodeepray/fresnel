"""
DuckDB connection for the API layer.

The API queries the same DuckDB file that MetricLogger writes to.
Reads go through this module; writes go through MetricLogger in the core package.
"""

from __future__ import annotations

from typing import Any
import duckdb

from ..config import get_settings

_conn: duckdb.DuckDBPyConnection | None = None


def get_conn() -> duckdb.DuckDBPyConnection:
    global _conn
    if _conn is None:
        settings = get_settings()
        # read_only=False so MetricLogger can also write via the same file;
        # DuckDB allows a single write connection + multiple read connections.
        _conn = duckdb.connect(settings.duckdb_path)
    return _conn


def close_conn() -> None:
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


def query(sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    """Run a SQL query and return rows as dicts."""
    conn = get_conn()
    result = conn.execute(sql, params or [])
    cols = [d[0] for d in result.description]
    return [dict(zip(cols, row)) for row in result.fetchall()]

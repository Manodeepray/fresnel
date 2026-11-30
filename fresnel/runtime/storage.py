"""Metric storage: DuckDB, one file, no server.

DuckDB rather than SQLite because metrics are a columnar read pattern -- "give
me loss for every step of this run" scans one column of millions of rows, and
that is what DuckDB is built for. Rather than Postgres because requiring a
server would break the zero-infrastructure promise.

Heavy artifacts do **not** go in here. A logit-lens grid is a float array of
(layers x top_k) per sampled step; stored as rows it would dwarf the metrics
table and be slow to read back. Those go to `artifacts/` as `.npy` with a row
in `artifacts` pointing at the path -- the database holds the index, the
filesystem holds the bytes.

`duckdb` is an optional dependency, so the import is deferred into `connect`.
Importing `fresnel.runtime` must stay cheap for the API process.
"""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from fresnel.runtime.control import metrics_db
from fresnel.runtime.events import StepEvent

if TYPE_CHECKING:
    import duckdb

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       VARCHAR PRIMARY KEY,
    graph_id     VARCHAR,
    name         VARCHAR,
    status       VARCHAR,
    started_at   DOUBLE,
    updated_at   DOUBLE,
    total_steps  INTEGER,
    config       VARCHAR
);

CREATE TABLE IF NOT EXISTS metric_points (
    run_id     VARCHAR NOT NULL,
    step       INTEGER NOT NULL,
    wall_time  DOUBLE,
    key        VARCHAR NOT NULL,
    value      DOUBLE
);

CREATE TABLE IF NOT EXISTS artifacts (
    run_id     VARCHAR NOT NULL,
    step       INTEGER NOT NULL,
    kind       VARCHAR NOT NULL,
    path       VARCHAR NOT NULL,
    meta       VARCHAR,
    created_at DOUBLE
);

CREATE TABLE IF NOT EXISTS alerts (
    run_id     VARCHAR NOT NULL,
    step       INTEGER,
    severity   VARCHAR,
    source     VARCHAR,
    message    VARCHAR,
    created_at DOUBLE
);

CREATE INDEX IF NOT EXISTS idx_metric_run_key ON metric_points (run_id, key);
CREATE INDEX IF NOT EXISTS idx_artifact_run ON artifacts (run_id, kind);
"""


_F = TypeVar("_F", bound=Callable[..., Any])

#: How long to wait for another process's DuckDB lock before giving up.
LOCK_TIMEOUT = 5.0


def _op(fn: _F) -> _F:
    """Mark a public operation: the connection is released when it returns.

    DuckDB allows **one process** to hold a database file at a time. A training
    run that kept its connection open would lock the API out of the metrics for
    the whole run -- exactly when the UI wants them. So each operation (or each
    `with storage:` block) opens, works, and lets go. Writes are buffered, so
    the trainer holds the lock for milliseconds per flush, not per step.
    """

    @functools.wraps(fn)
    def wrapper(self: Storage, *args: Any, **kwargs: Any) -> Any:
        self._depth += 1
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._depth -= 1
            if self._depth == 0 and not self.hold:
                self._release()

    return wrapper  # type: ignore[return-value]


class Storage:
    """A DuckDB-backed metric store.

    Writes are buffered. A per-step insert costs more than a training step on a
    small CPU model, which would make FRESNEL's overhead visible in exactly the
    setup people use to try it out.

    Connections are short-lived (see `_op`) so a live run and the API can share
    the file. Pass `hold=True` for single-process batch work where reopening
    would be wasted effort.
    """

    def __init__(
        self,
        path: str | Path = "runs.duckdb",
        *,
        buffer: int = 200,
        hold: bool = False,
        lock_timeout: float = LOCK_TIMEOUT,
    ) -> None:
        # Relative paths resolve against the FRESNEL home, not the cwd.
        self.path = metrics_db(path)
        self.buffer_limit = max(1, buffer)
        self.hold = hold
        self.lock_timeout = lock_timeout
        self._conn: duckdb.DuckDBPyConnection | None = None
        self._pending: list[tuple[str, int, float, str, float]] = []
        self._depth = 0

    # -- connection ----------------------------------------------------------

    def connect(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            import duckdb  # deferred: optional dependency

            self.path.parent.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + self.lock_timeout
            delay = 0.01
            while True:
                try:
                    self._conn = duckdb.connect(str(self.path))
                    break
                except duckdb.IOException as exc:
                    # Another process (a run, or the API) holds the file for
                    # a moment. Wait it out; give up only after lock_timeout.
                    if "lock" not in str(exc).lower() or time.monotonic() > deadline:
                        raise
                    time.sleep(delay)
                    delay = min(delay * 2, 0.2)
            self._conn.execute(SCHEMA)
        return self._conn

    def _release(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def close(self) -> None:
        self.flush()
        self._release()

    def __enter__(self) -> Storage:
        self._depth += 1
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self._depth -= 1
        if self._depth == 0:
            self.close()

    # -- writes --------------------------------------------------------------

    @_op
    def record_run(
        self,
        run_id: str,
        *,
        graph_id: str = "",
        name: str = "",
        status: str = "running",
        total_steps: int | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        now = time.time()
        self.connect().execute(
            """
            INSERT INTO runs
                (run_id, graph_id, name, status, started_at, updated_at,
                 total_steps, config)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (run_id) DO UPDATE SET
                status = excluded.status,
                updated_at = excluded.updated_at,
                total_steps = excluded.total_steps
            """,
            [
                run_id,
                graph_id,
                name,
                status,
                now,
                now,
                total_steps,
                json.dumps(dict(config or {})),
            ],
        )

    @_op
    def set_run_status(self, run_id: str, status: str) -> None:
        self.connect().execute(
            "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
            [status, time.time(), run_id],
        )

    @_op
    def log_event(self, event: StepEvent) -> None:
        """Buffer one step's scalars. Flushes when the buffer fills."""
        if event.loss is not None:
            self._pending.append(
                (event.run_id, event.step, event.wall_time, "loss", float(event.loss))
            )
        for key, value in event.metrics.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            self._pending.append(
                (event.run_id, event.step, event.wall_time, key, numeric)
            )
        if len(self._pending) >= self.buffer_limit:
            self.flush()

    @_op
    def flush(self) -> None:
        if not self._pending:
            return
        # Connections are opened per operation (see `_op`), so open one here.
        self.connect().executemany(
            "INSERT INTO metric_points (run_id, step, wall_time, key, value)"
            " VALUES (?, ?, ?, ?, ?)",
            self._pending,
        )
        self._pending.clear()

    @_op
    def log_artifact(
        self,
        run_id: str,
        step: int,
        kind: str,
        path: str | Path,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.connect().execute(
            "INSERT INTO artifacts (run_id, step, kind, path, meta, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [run_id, step, kind, str(path), json.dumps(dict(meta or {})), time.time()],
        )

    @_op
    def log_alert(
        self,
        run_id: str,
        message: str,
        *,
        step: int | None = None,
        severity: str = "warning",
        source: str = "",
    ) -> None:
        self.connect().execute(
            "INSERT INTO alerts (run_id, step, severity, source, message, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [run_id, step, severity, source, message, time.time()],
        )

    @_op
    def delete_run(self, run_id: str) -> None:
        """Remove every row for `run_id`. Used by `fresnel.runtime.meta.delete_run`."""
        self.flush()
        conn = self.connect()
        for table in ("metric_points", "artifacts", "alerts", "runs"):
            conn.execute(f"DELETE FROM {table} WHERE run_id = ?", [run_id])

    # -- reads ---------------------------------------------------------------

    @_op
    def series(self, run_id: str, key: str) -> list[tuple[int, float]]:
        self.flush()
        rows = (
            self.connect()
            .execute(
                "SELECT step, value FROM metric_points WHERE run_id = ? AND key = ?"
                " ORDER BY step",
                [run_id, key],
            )
            .fetchall()
        )
        return [(int(s), float(v)) for s, v in rows]

    @_op
    def keys(self, run_id: str) -> list[str]:
        self.flush()
        rows = (
            self.connect()
            .execute(
                "SELECT DISTINCT key FROM metric_points WHERE run_id = ? ORDER BY key",
                [run_id],
            )
            .fetchall()
        )
        return [r[0] for r in rows]

    @_op
    def runs(self) -> list[dict[str, Any]]:
        rows = (
            self.connect()
            .execute("SELECT * FROM runs ORDER BY started_at DESC")
            .fetchall()
        )
        columns = [d[0] for d in self.connect().description or []]
        return [dict(zip(columns, row, strict=False)) for row in rows]

    @_op
    def artifacts(self, run_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT step, kind, path, meta FROM artifacts WHERE run_id = ?"
        params: list[Any] = [run_id]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        rows = self.connect().execute(sql + " ORDER BY step", params).fetchall()
        return [
            {
                "step": int(s),
                "kind": k,
                "path": p,
                "meta": json.loads(m) if m else {},
            }
            for s, k, p, m in rows
        ]

    @_op
    def latest(
        self, run_id: str, keys: Sequence[str] | None = None
    ) -> dict[str, float]:
        """Most recent value per metric key. What the UI's stat tiles read."""
        self.flush()
        sql = """
            SELECT key, value FROM metric_points mp
            WHERE run_id = ? AND step = (
                SELECT MAX(step) FROM metric_points
                WHERE run_id = mp.run_id AND key = mp.key
            )
        """
        params: list[Any] = [run_id]
        if keys:
            placeholders = ", ".join("?" for _ in keys)
            sql += f" AND key IN ({placeholders})"
            params.extend(keys)
        rows = self.connect().execute(sql, params).fetchall()
        return {k: float(v) for k, v in rows}


def write_npy(path: str | Path, array: Iterable[Any]) -> Path:
    """Save an array to `.npy`, creating parent directories.

    Here rather than in an observer so every observer writes artifacts the same
    way and the storage layer stays the only thing that touches paths.
    """
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.asarray(array))
    return target if target.suffix == ".npy" else target.with_suffix(".npy")

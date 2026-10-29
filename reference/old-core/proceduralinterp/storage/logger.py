"""
MetricLogger — writes training metrics to DuckDB (time-series) and
optionally publishes StepSummary events to Redis pub/sub for live UI streaming.

Design: fire-and-forget from the training loop. All I/O is synchronous
but isolated — failures are caught and never propagate to training.

See system-design/05-storage-logging.md.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..models.metrics import StepSummary, MetricPoint, Alert

if TYPE_CHECKING:
    import duckdb
    import redis

logger = logging.getLogger(__name__)

_DUCKDB_SCHEMA = """
CREATE TABLE IF NOT EXISTS metric_points (
    run_id      VARCHAR NOT NULL,
    step        INTEGER NOT NULL,
    key         VARCHAR NOT NULL,
    value       DOUBLE  NOT NULL,
    module      VARCHAR,
    ts          DOUBLE  NOT NULL,
    PRIMARY KEY (run_id, step, key)
);

CREATE TABLE IF NOT EXISTS alerts (
    run_id      VARCHAR  NOT NULL,
    step        INTEGER  NOT NULL,
    severity    VARCHAR  NOT NULL,
    module      VARCHAR  NOT NULL,
    layer       VARCHAR,
    message     TEXT     NOT NULL,
    ts          DOUBLE   NOT NULL
);

CREATE TABLE IF NOT EXISTS step_summaries (
    run_id      VARCHAR  NOT NULL,
    step        INTEGER  NOT NULL,
    loss        DOUBLE,
    ts          DOUBLE   NOT NULL,
    PRIMARY KEY (run_id, step)
);
"""


class MetricLogger:
    """
    Writes StepSummary records produced by the tracker into DuckDB.
    Optionally publishes to a Redis channel for live UI streaming.

    Usage:
        log = MetricLogger(db_path="metrics.duckdb", redis_url="redis://localhost:6379")
        log.log(step_summary)
    """

    def __init__(
        self,
        db_path: str | Path = "proceduralinterp_metrics.duckdb",
        redis_url: str | None = None,
        redis_channel_prefix: str = "proceduralinterp:metrics",
        buffer_size: int = 50,
    ) -> None:
        self._db_path = str(db_path)
        self._redis_url = redis_url
        self._channel_prefix = redis_channel_prefix
        self._buffer_size = buffer_size
        self._conn: "duckdb.DuckDBPyConnection | None" = None
        self._redis: "redis.Redis | None" = None
        self._setup()

    def _setup(self) -> None:
        try:
            import duckdb
            self._conn = duckdb.connect(self._db_path)
            self._conn.execute(_DUCKDB_SCHEMA)
        except Exception as e:
            logger.warning("DuckDB init failed — metrics will not be persisted: %s", e)

        if self._redis_url:
            try:
                import redis as redis_lib
                self._redis = redis_lib.from_url(self._redis_url, decode_responses=True)
                self._redis.ping()
            except Exception as e:
                logger.warning("Redis init failed — live streaming disabled: %s", e)
                self._redis = None

    def log(self, summary: StepSummary) -> None:
        """Write a StepSummary. Silent on failure — must never crash training."""
        try:
            self._write_duckdb(summary)
            self._publish_redis(summary)
        except Exception as e:
            logger.debug("MetricLogger.log failed at step %d: %s", summary.step, e)

    def _write_duckdb(self, summary: StepSummary) -> None:
        if self._conn is None:
            return

        self._conn.execute(
            "INSERT OR REPLACE INTO step_summaries VALUES (?, ?, ?, ?)",
            [summary.run_id, summary.step, summary.loss, summary.timestamp],
        )

        rows = [
            (summary.run_id, summary.step, k, v, None, summary.timestamp)
            for k, v in summary.metrics.items()
        ]
        if rows:
            self._conn.executemany(
                "INSERT OR REPLACE INTO metric_points VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

        alert_rows = [
            (
                summary.run_id, summary.step,
                a.severity.value, a.module, a.layer,
                a.message, a.timestamp,
            )
            for a in summary.alerts
        ]
        if alert_rows:
            self._conn.executemany(
                "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?)",
                alert_rows,
            )

    def _publish_redis(self, summary: StepSummary) -> None:
        if self._redis is None:
            return
        channel = f"{self._channel_prefix}:{summary.run_id}"
        payload = json.dumps({
            "step": summary.step,
            "loss": summary.loss,
            "metrics": summary.metrics,
            "alerts": [a.model_dump() for a in summary.alerts],
            "ts": summary.timestamp,
        })
        self._redis.publish(channel, payload)

    def query(
        self,
        run_id: str,
        key: str,
        from_step: int = 0,
        to_step: int | None = None,
    ) -> list[tuple[int, float]]:
        """Return (step, value) pairs for a given metric key."""
        if self._conn is None:
            return []
        sql = (
            "SELECT step, value FROM metric_points "
            "WHERE run_id=? AND key=? AND step>=?"
        )
        params: list[Any] = [run_id, key, from_step]
        if to_step is not None:
            sql += " AND step<=?"
            params.append(to_step)
        sql += " ORDER BY step"
        return self._conn.execute(sql, params).fetchall()

    def get_alerts(self, run_id: str, from_step: int = 0) -> list[dict[str, Any]]:
        if self._conn is None:
            return []
        rows = self._conn.execute(
            "SELECT step, severity, module, layer, message, ts "
            "FROM alerts WHERE run_id=? AND step>=? ORDER BY step",
            [run_id, from_step],
        ).fetchall()
        keys = ["step", "severity", "module", "layer", "message", "ts"]
        return [dict(zip(keys, r)) for r in rows]

    def close(self) -> None:
        if self._conn:
            self._conn.close()
        if self._redis:
            self._redis.close()

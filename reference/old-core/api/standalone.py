"""
Standalone API — DuckDB only. No PostgreSQL or Redis required.

Start with:
    source /home/manodeep/projects/NN/.venv/bin/activate
    uvicorn api.standalone:app --reload --port 8000

Serves the metrics already written by MetricLogger to nanogpt_interp.duckdb.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

DB_PATH = os.getenv("DUCKDB_PATH", "nanogpt_interp.duckdb")

app = FastAPI(title="ProceduralInterp — standalone", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── DB helpers ────────────────────────────────────────────────────────────────

def db() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(DB_PATH, read_only=True)


def q(sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    conn = db()
    result = conn.execute(sql, params or [])
    cols = [d[0] for d in result.description]
    rows = [dict(zip(cols, row)) for row in result.fetchall()]
    conn.close()
    return rows


# ── Runs (derived from DuckDB) ────────────────────────────────────────────────

@app.get("/runs")
async def list_runs() -> dict[str, Any]:
    rows = q("""
        SELECT
            run_id,
            MIN(ts)     AS started_at,
            MAX(ts)     AS last_seen,
            MAX(step)   AS max_step,
            MIN(loss)   AS best_loss,
            (SELECT loss FROM step_summaries s2
             WHERE s2.run_id = s.run_id ORDER BY step DESC LIMIT 1) AS last_loss
        FROM step_summaries s
        GROUP BY run_id
        ORDER BY last_seen DESC
    """)
    return {"runs": rows}


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    rows = q("SELECT * FROM step_summaries WHERE run_id=? ORDER BY step DESC LIMIT 1", [run_id])
    if not rows:
        raise HTTPException(404, f"Run {run_id!r} not found")
    keys = q(
        "SELECT DISTINCT key FROM metric_points WHERE run_id=? ORDER BY key",
        [run_id],
    )
    return {**rows[0], "metric_keys": [r["key"] for r in keys]}


# ── Metrics ───────────────────────────────────────────────────────────────────

@app.get("/runs/{run_id}/loss")
async def get_loss(run_id: str) -> dict[str, Any]:
    rows = q(
        "SELECT step, loss FROM step_summaries WHERE run_id=? AND loss IS NOT NULL ORDER BY step",
        [run_id],
    )
    return {"run_id": run_id, "curve": rows}


@app.get("/runs/{run_id}/metrics")
async def get_metrics(
    run_id: str,
    key: str | None = Query(None),
    prefix: str | None = Query(None),
    from_step: int = Query(0, ge=0),
    limit: int = Query(5000, le=50000),
) -> dict[str, Any]:
    sql = "SELECT step, key, value FROM metric_points WHERE run_id=? AND step>=?"
    params: list[Any] = [run_id, from_step]
    if key:
        sql += " AND key=?"
        params.append(key)
    elif prefix:
        sql += " AND key LIKE ?"
        params.append(f"{prefix}%")
    sql += f" ORDER BY step, key LIMIT {limit}"
    rows = q(sql, params)
    return {"run_id": run_id, "count": len(rows), "points": rows}


@app.get("/runs/{run_id}/metrics/keys")
async def get_keys(run_id: str, prefix: str | None = Query(None)) -> dict[str, Any]:
    sql = "SELECT DISTINCT key FROM metric_points WHERE run_id=?"
    params: list[Any] = [run_id]
    if prefix:
        sql += " AND key LIKE ?"
        params.append(f"{prefix}%")
    sql += " ORDER BY key"
    rows = q(sql, params)
    return {"keys": [r["key"] for r in rows]}


@app.get("/runs/{run_id}/alerts")
async def get_alerts(run_id: str) -> dict[str, Any]:
    rows = q(
        "SELECT step, severity, module, layer, message, ts FROM alerts WHERE run_id=? ORDER BY step DESC LIMIT 200",
        [run_id],
    )
    return {"run_id": run_id, "alerts": rows}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "db": DB_PATH}

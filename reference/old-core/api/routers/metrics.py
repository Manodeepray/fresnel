"""
Metrics router — query historical metric data from DuckDB.
Live streaming goes through WebSocket (/ws/{run_id}).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from typing import Any

from ..db.duckdb import query as dq
from ..websocket.manager import manager

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/{run_id}")
async def get_metrics(
    run_id: str,
    key: str | None = Query(None, description="Filter to a specific metric key"),
    from_step: int = Query(0, ge=0),
    to_step: int | None = Query(None, ge=0),
    limit: int = Query(5000, le=50000),
) -> dict[str, Any]:
    """Return metric time-series for a run, optionally filtered by key and step range."""
    sql = "SELECT step, key, value, ts FROM metric_points WHERE run_id=?"
    params: list[Any] = [run_id]

    if key:
        sql += " AND key=?"
        params.append(key)
    if from_step:
        sql += " AND step>=?"
        params.append(from_step)
    if to_step is not None:
        sql += " AND step<=?"
        params.append(to_step)

    sql += f" ORDER BY step LIMIT {limit}"

    rows = dq(sql, params)
    return {"run_id": run_id, "count": len(rows), "points": rows}


@router.get("/{run_id}/keys")
async def get_metric_keys(run_id: str) -> dict[str, Any]:
    """List all metric keys recorded for a run."""
    rows = dq(
        "SELECT DISTINCT key FROM metric_points WHERE run_id=? ORDER BY key",
        [run_id],
    )
    return {"run_id": run_id, "keys": [r["key"] for r in rows]}


@router.get("/{run_id}/alerts")
async def get_alerts(
    run_id: str,
    severity: str | None = Query(None),
    from_step: int = Query(0, ge=0),
) -> dict[str, Any]:
    sql = "SELECT step, severity, module, layer, message, ts FROM alerts WHERE run_id=? AND step>=?"
    params: list[Any] = [run_id, from_step]
    if severity:
        sql += " AND severity=?"
        params.append(severity)
    sql += " ORDER BY step DESC LIMIT 500"
    rows = dq(sql, params)
    return {"run_id": run_id, "count": len(rows), "alerts": rows}


@router.get("/{run_id}/loss")
async def get_loss_curve(
    run_id: str,
    from_step: int = Query(0, ge=0),
) -> dict[str, Any]:
    rows = dq(
        "SELECT step, loss FROM step_summaries WHERE run_id=? AND step>=? AND loss IS NOT NULL ORDER BY step",
        [run_id, from_step],
    )
    return {"run_id": run_id, "curve": rows}


@router.websocket("/ws/{run_id}")
async def ws_metrics(ws: WebSocket, run_id: str) -> None:
    """Live metric stream. Client connects and receives StepSummary JSON as events arrive."""
    await manager.connect(run_id, ws)
    try:
        while True:
            # Keep connection alive; server pushes data via manager.broadcast()
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(run_id, ws)

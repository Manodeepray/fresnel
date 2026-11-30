"""Runs-tab endpoints: the run table and param diffs across runs.

Thin shell over `fresnel.runtime.compare`. Prefixed `/compare` rather than
`/runs/...` so the paths cannot collide with `GET /runs/{run_id}`.
Metric overlays need no endpoint: the UI fetches `GET /runs/{id}/metrics` for
each selected run.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fresnel.errors import ControlError
from fresnel.runtime.compare import diff_params, summarize_runs
from fresnel.runtime.meta import delete_run, update_meta

router = APIRouter(prefix="/compare", tags=["runs"])


@router.get("/runs")
def compare_runs(db: str = "runs.duckdb") -> list[dict[str, Any]]:
    """Every run with trainer, graph, lineage parent and latest metrics."""
    return summarize_runs(db=db)


@router.get("/diff")
def compare_diff(ids: str) -> dict[str, Any]:
    """Node params that differ across a comma-separated list of run ids."""
    run_ids = [i for i in ids.split(",") if i]
    if len(run_ids) < 2:
        raise HTTPException(422, "need at least two run ids")
    return diff_params(run_ids)


class MetaPatch(BaseModel):
    tags: list[str] | None = None
    notes: str | None = None
    archived: bool | None = None


@router.patch("/runs/{run_id}/meta")
def patch_meta(run_id: str, body: MetaPatch) -> dict[str, Any]:
    """Set tags / notes / archived on a run. Only the fields sent change."""
    _check_id(run_id)
    try:
        return update_meta(run_id, **body.model_dump(exclude_none=True))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.delete("/runs/{run_id}")
def remove_run(run_id: str, db: str = "runs.duckdb") -> dict[str, str]:
    """Delete a finished run's directory and metrics. The UI confirms first."""
    _check_id(run_id)
    try:
        delete_run(run_id, db=db)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ControlError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"deleted": run_id}


def _check_id(run_id: str) -> None:
    # Refuse ids that could escape the runs root (`..`, slashes).
    from api.training import _ID

    if not _ID.match(run_id):
        raise HTTPException(400, f"invalid run id {run_id!r}")

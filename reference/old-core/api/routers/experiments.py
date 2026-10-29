"""
Experiments router — CRUD for experiments and runs against PostgreSQL.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..db import postgres as pg

router = APIRouter(prefix="/experiments", tags=["experiments"])


# ── Request / response bodies ───────────────────────────────────────────

class CreateExperimentRequest(BaseModel):
    name: str
    description: str = ""
    tags: list[str] = []


class CreateRunRequest(BaseModel):
    experiment_id: str
    name: str | None = None
    config: dict[str, Any]
    tags: list[str] = []


# ── Experiments ─────────────────────────────────────────────────────────

@router.post("/")
async def create_experiment(body: CreateExperimentRequest) -> dict[str, Any]:
    exp_id = f"exp_{uuid.uuid4().hex[:8]}"
    now = time.time()
    await pg.execute(
        "INSERT INTO experiments VALUES ($1,$2,$3,$4,$5,$6)",
        exp_id, body.name, body.description, body.tags, None, now,
    )
    return {"experiment_id": exp_id, "name": body.name}


@router.get("/")
async def list_experiments() -> dict[str, Any]:
    rows = await pg.fetch("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 100")
    return {"experiments": rows}


@router.get("/{experiment_id}")
async def get_experiment(experiment_id: str) -> dict[str, Any]:
    row = await pg.fetchrow("SELECT * FROM experiments WHERE experiment_id=$1", experiment_id)
    if not row:
        raise HTTPException(404, f"Experiment {experiment_id!r} not found")
    runs = await pg.fetch(
        "SELECT run_id, name, state, current_step, loss, created_at FROM runs WHERE experiment_id=$1 ORDER BY created_at DESC",
        experiment_id,
    )
    return {**row, "runs": runs}


# ── Runs ─────────────────────────────────────────────────────────────────

@router.post("/runs")
async def create_run(body: CreateRunRequest) -> dict[str, Any]:
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    now = time.time()
    await pg.execute(
        "INSERT INTO runs (run_id,experiment_id,name,state,config,current_step,tags,notes,created_at,updated_at) "
        "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
        run_id, body.experiment_id, body.name, "idle",
        body.config, 0, body.tags, "", now, now,
    )
    return {"run_id": run_id}


@router.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    row = await pg.fetchrow("SELECT * FROM runs WHERE run_id=$1", run_id)
    if not row:
        raise HTTPException(404, f"Run {run_id!r} not found")
    return row


@router.patch("/runs/{run_id}/state")
async def update_run_state(run_id: str, state: str) -> dict[str, Any]:
    valid = {"idle", "running", "pausing", "paused", "resuming", "evaluating", "intervening", "ended", "failed"}
    if state not in valid:
        raise HTTPException(400, f"Invalid state {state!r}")
    await pg.execute(
        "UPDATE runs SET state=$1, updated_at=$2 WHERE run_id=$3",
        state, time.time(), run_id,
    )
    return {"run_id": run_id, "state": state}


@router.get("/runs/{run_id}/interventions")
async def get_interventions(run_id: str) -> dict[str, Any]:
    rows = await pg.fetch(
        "SELECT * FROM interventions WHERE run_id=$1 ORDER BY created_at DESC",
        run_id,
    )
    return {"run_id": run_id, "interventions": rows}

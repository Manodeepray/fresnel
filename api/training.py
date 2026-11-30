"""Training-tab endpoints: the dataset preview and logged generations of a run.

Both are JSON files the trainer writes into the run's `artifacts/` directory
(`dataset.json`, `samples_<step>.json`). They are read straight from disk rather
than through the DuckDB index, so they work even for a run with no DuckDB
logger wired. Metrics still come from `GET /runs/{id}/metrics`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from fresnel.runtime.control import RunDirs

router = APIRouter(tags=["training"])

_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def run_artifacts(run_id: str) -> Path:
    """The run's artifact dir, refusing ids that could escape the runs root."""
    if not _ID.match(run_id):
        raise HTTPException(400, f"invalid run id {run_id!r}")
    dirs = RunDirs.for_run(run_id)
    if not dirs.root.is_dir():
        raise HTTPException(404, f"no run {run_id}")
    return dirs.artifacts


@router.get("/runs/{run_id}/dataset")
def get_dataset(run_id: str) -> dict[str, Any]:
    path = run_artifacts(run_id) / "dataset.json"
    if not path.is_file():
        raise HTTPException(404, "this run's dataset has no preview")
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


@router.get("/runs/{run_id}/samples")
def get_samples(run_id: str, step: int | None = None) -> dict[str, Any]:
    """Logged generations. `steps` lists every logged step; `rows` is one step's
    table (the requested one, else the latest)."""
    art = run_artifacts(run_id)
    files = sorted(art.glob("samples_*.json"))
    steps = [int(f.stem.split("_")[1]) for f in files]
    if not files:
        return {"steps": [], "step": None, "rows": []}
    pick = files[-1] if step is None else art / f"samples_{step:06d}.json"
    if not pick.is_file():
        raise HTTPException(404, f"no samples at step {step}")
    data = json.loads(pick.read_text(encoding="utf-8"))
    return {"steps": steps, "step": data["step"], "rows": data["rows"]}

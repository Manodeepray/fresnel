"""FastAPI application.

The API is a thin shell over `fresnel`. Every meaningful operation -- validate,
compile, launch, control -- is a library call, because the library has to work
without the API and the API must not become the only place some behaviour lives.
If an endpoint here starts growing logic, that logic belongs in `fresnel/`.

Notably absent: anything that executes a graph. `POST /runs` compiles and spawns
a detached subprocess via `fresnel.runtime.launch`. The server does not train,
hold the model, or own the run -- which is why restarting the API leaves a
running experiment untouched.

    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.agent import router as agent_router
from api.inspector import router as inspector_router
from api.plugins import router as plugins_router
from api.runs import router as runs_router
from api.system import router as system_router
from api.training import router as training_router
from api.wsp import router as wsp_router
from fresnel.errors import ControlError, FresnelError, GraphError, ValidationError
from fresnel.graph.compile import compile_graph
from fresnel.graph.schema import Graph
from fresnel.graph.validate import validate
from fresnel.registry import palette
from fresnel.runtime import plugins
from fresnel.runtime.control import (
    ControlCommand,
    ControlFile,
    RunDirs,
    list_runs,
)
from fresnel.runtime.graphstore import GraphStore
from fresnel.runtime.health import check as health_check
from fresnel.runtime.launch import is_alive, launch, prepare, reap_finished
from fresnel.runtime.storage import Storage

STREAM_INTERVAL = 0.5
"""Seconds between pushes on the live WebSocket.

Polling rather than a message broker, deliberately: Redis would buy sub-second
latency that nobody watching a loss curve can perceive, at the cost of the
zero-infrastructure promise.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.store = GraphStore()
    plugins.enable()
    yield


app = FastAPI(
    title="FRESNEL",
    version="0.1.0",
    description="A visual IDE for training and interpretability experiments.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    # Only the Vite dev server's origin. The dev proxy and `fresnel serve` are
    # same-origin and need no CORS at all; "*" would let any web page you
    # visit call this API -- which can launch Python -- from your browser.
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(training_router)
app.include_router(inspector_router)
app.include_router(runs_router)
app.include_router(system_router)
app.include_router(agent_router)
app.include_router(plugins_router)
app.include_router(wsp_router)


def store() -> GraphStore:
    # Lazily too: mounted under `fresnel serve`, this app's lifespan never runs.
    if not hasattr(app.state, "store"):
        app.state.store = GraphStore()
        plugins.enable()  # user plugin nodes join the palette
    return app.state.store  # type: ignore[no-any-return]


# -- models ------------------------------------------------------------------


class GraphPayload(BaseModel):
    """A graph document, as the canvas sends it."""

    model_config = {"extra": "allow"}

    id: str
    name: str = ""
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    fresnel_version: str | None = None
    created_at: str | None = None


class ControlPayload(BaseModel):
    command: ControlCommand


class LaunchPayload(BaseModel):
    graph_id: str | None = None
    graph: GraphPayload | None = None
    run_id: str | None = None


# -- error translation -------------------------------------------------------


def _to_graph(payload: GraphPayload) -> Graph:
    try:
        return Graph.from_dict(payload.model_dump(exclude_none=True))
    except GraphError as exc:
        raise HTTPException(422, str(exc)) from exc


def _problems(graph: Graph) -> list[dict[str, Any]]:
    """Validation problems, shaped so the canvas can highlight them."""
    return [
        {"message": p.message, "node_id": p.node_id, "port": p.port}
        for p in validate(graph, strict=False)
    ]


# -- nodes -------------------------------------------------------------------


@app.get("/nodes")
def get_nodes() -> dict[str, Any]:
    """The node palette.

    The canvas builds its entire palette -- sockets, inspector fields,
    validation hints -- from this response. That is what makes registering a new
    node enough to make it appear in the UI with no frontend change.
    """
    return palette()


# -- graphs ------------------------------------------------------------------


@app.get("/graphs")
def list_graphs() -> list[dict[str, Any]]:
    return store().list()


@app.get("/graphs/{graph_id}")
def get_graph(graph_id: str) -> dict[str, Any]:
    try:
        return store().get(graph_id).to_dict()
    except GraphError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.put("/graphs/{graph_id}")
def put_graph(graph_id: str, payload: GraphPayload) -> dict[str, Any]:
    if payload.id != graph_id:
        raise HTTPException(422, "graph id in body does not match the URL")
    graph = _to_graph(payload)
    try:
        saved = store().save(graph)
    except GraphError as exc:
        raise HTTPException(422, str(exc)) from exc
    # Saved unconditionally, then validated. A half-wired graph is a normal
    # intermediate state while building one; refusing to save it would lose
    # work every time the user pauses mid-edit.
    return {"graph": saved.to_dict(), "problems": _problems(saved)}


@app.delete("/graphs/{graph_id}")
def delete_graph(graph_id: str) -> dict[str, str]:
    store().delete(graph_id)
    return {"status": "deleted"}


@app.post("/graphs/validate")
def validate_graph(payload: GraphPayload) -> dict[str, Any]:
    """Live validation for the canvas, on every edit."""
    graph = _to_graph(payload)
    problems = _problems(graph)
    return {"valid": not problems, "problems": problems}


@app.post("/graphs/compile")
def compile_endpoint(payload: GraphPayload) -> dict[str, Any]:
    """Compile without running -- the Eject preview."""
    graph = _to_graph(payload)
    try:
        return {"source": compile_graph(graph)}
    except (ValidationError, FresnelError) as exc:
        raise HTTPException(422, str(exc)) from exc


# -- runs --------------------------------------------------------------------


TERMINAL = {"finished", "failed", "stopped"}


@app.get("/runs")
def get_runs() -> list[dict[str, Any]]:
    runs = list_runs()
    # Runs we launched are our children, and nothing has waited on them. Reap
    # them here so they stop showing up as live processes.
    reap_finished([int(e.get("pid") or 0) for e in runs if e.get("pid")])
    for entry in runs:
        entry["alive"] = _alive(entry)
    return runs


def _alive(status: dict[str, Any]) -> bool:
    """A run is live only if its recorded state says so and the pid is real."""
    if str(status.get("status")) in TERMINAL:
        return False
    return is_alive(int(status.get("pid") or 0))


@app.post("/runs")
def create_run(payload: LaunchPayload) -> dict[str, Any]:
    """Compile a graph and launch it as a detached process."""
    if payload.graph is not None:
        graph = _to_graph(payload.graph)
        store().save(graph)
    elif payload.graph_id:
        try:
            graph = store().get(payload.graph_id)
        except GraphError as exc:
            raise HTTPException(404, str(exc)) from exc
    else:
        raise HTTPException(422, "provide either graph_id or graph")

    try:
        run = launch(graph, run_id=payload.run_id)
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return run.to_dict()


@app.post("/runs/preview")
def preview_run(payload: LaunchPayload) -> dict[str, Any]:
    """Prepare a run directory without starting it.

    Lets the UI show the exact script that is about to execute, before anything
    runs -- which is the honest version of "are you sure".
    """
    if payload.graph is None:
        raise HTTPException(422, "provide a graph")
    graph = _to_graph(payload.graph)
    try:
        run_id, dirs, script = prepare(graph, run_id=payload.run_id)
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "run_id": run_id,
        "dir": str(dirs.root),
        "script": script.read_text(encoding="utf-8"),
    }


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    try:
        status = ControlFile(run_id=run_id).read_status()
    except ControlError as exc:
        raise HTTPException(404, str(exc)) from exc
    reap_finished([int(status.get("pid") or 0)])
    status["alive"] = _alive(status)
    return status


@app.post("/runs/{run_id}/control")
def control_run(run_id: str, payload: ControlPayload) -> dict[str, Any]:
    dirs = RunDirs.for_run(run_id)
    if not dirs.root.is_dir():
        raise HTTPException(404, f"no run {run_id}")
    ControlFile(run_id=run_id).send(payload.command)
    # Commands land at the next step boundary -- that is what makes pause safe,
    # and the UI should say so rather than appear to have done nothing.
    return {
        "status": "queued",
        "command": str(payload.command),
        "note": "applied at the next step boundary",
    }


@app.get("/runs/{run_id}/script")
def get_run_script(run_id: str) -> dict[str, Any]:
    """Eject: the script this run actually executed.

    Not regenerated -- read from disk. The point of "eject" is to show what ran,
    not what would run now.
    """
    dirs = RunDirs.for_run(run_id)
    if not dirs.script.is_file():
        raise HTTPException(404, f"no script for run {run_id}")
    return {"run_id": run_id, "source": dirs.script.read_text(encoding="utf-8")}


@app.get("/runs/{run_id}/graph")
def get_run_graph(run_id: str) -> dict[str, Any]:
    dirs = RunDirs.for_run(run_id)
    if not dirs.graph.is_file():
        raise HTTPException(404, f"no graph for run {run_id}")
    return json.loads(dirs.graph.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/logs")
def get_run_logs(run_id: str, lines: int = 200) -> dict[str, Any]:
    dirs = RunDirs.for_run(run_id)
    if not dirs.stdout.is_file():
        return {"run_id": run_id, "lines": []}
    text = dirs.stdout.read_text(encoding="utf-8", errors="replace")
    return {"run_id": run_id, "lines": text.splitlines()[-lines:]}


# -- metrics -----------------------------------------------------------------


@app.get("/runs/{run_id}/metrics")
def get_metrics(run_id: str, db: str = "runs.duckdb", keys: str = "") -> dict[str, Any]:
    """Metric series for a run.

    Reads the DuckDB file the run's logger wrote. The API never writes metrics;
    the training process owns that file.
    """
    storage = Storage(db)
    try:
        wanted = [k for k in keys.split(",") if k] or storage.keys(run_id)
        series = {k: storage.series(run_id, k) for k in wanted}
        return {
            "run_id": run_id,
            "keys": storage.keys(run_id),
            "series": series,
            "latest": storage.latest(run_id),
            # Health alerts over whatever series were fetched (all, by default).
            "alerts": [a.to_dict() for a in health_check(series)],
        }
    finally:
        storage.close()


@app.get("/runs/{run_id}/artifacts")
def get_artifacts(
    run_id: str, kind: str = "", db: str = "runs.duckdb"
) -> list[dict[str, Any]]:
    storage = Storage(db)
    try:
        return storage.artifacts(run_id, kind or None)
    finally:
        storage.close()


@app.get("/runs/{run_id}/artifacts/{step}")
def get_artifact_data(
    run_id: str, step: int, kind: str = "logit_lens", db: str = "runs.duckdb"
) -> dict[str, Any]:
    """Load one artifact's array, for the UI to render.

    Resolved through the storage index rather than by building a path from the
    URL, so a crafted `run_id` cannot reach outside the artifact directory.
    """
    storage = Storage(db)
    try:
        rows = [a for a in storage.artifacts(run_id, kind) if a["step"] == step]
    finally:
        storage.close()

    if not rows:
        raise HTTPException(404, f"no {kind} artifact at step {step}")

    path = Path(rows[0]["path"])
    if not path.is_file():
        raise HTTPException(404, f"artifact file is missing: {path}")

    import numpy as np

    return {
        "run_id": run_id,
        "step": step,
        "kind": kind,
        "meta": rows[0]["meta"],
        "data": np.load(path).tolist(),
    }


# -- live stream -------------------------------------------------------------


@app.websocket("/ws/runs/{run_id}")
async def stream_run(socket: WebSocket, run_id: str, db: str = "runs.duckdb") -> None:
    """Push status and new metrics as they appear.

    Sends only points past the high-water mark, so a long run does not re-send
    its whole history every tick. The client gets one backfill on connect and
    deltas thereafter.
    """
    await socket.accept()
    control = ControlFile(run_id=run_id)
    storage = Storage(db)
    last_step = -1

    try:
        while True:
            try:
                status = control.read_status()
            except ControlError:
                status = {"run_id": run_id, "status": "unknown"}
            status["alive"] = _alive(status)

            series: dict[str, list[list[float]]] = {}
            # One short connection per tick: the run process needs the same
            # file between ticks (DuckDB allows one process at a time).
            with storage:
                for key in storage.keys(run_id):
                    fresh = [
                        [step, value]
                        for step, value in storage.series(run_id, key)
                        if step > last_step
                    ]
                    if fresh:
                        series[key] = fresh

            if series:
                last_step = max(
                    int(point[0]) for points in series.values() for point in points
                )

            await socket.send_json({"type": "tick", "status": status, "series": series})

            if status.get("status") in {"finished", "failed", "stopped"} and not series:
                await socket.send_json({"type": "end", "status": status})
                break

            await asyncio.sleep(STREAM_INTERVAL)
    except WebSocketDisconnect:
        pass
    finally:
        storage.close()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}

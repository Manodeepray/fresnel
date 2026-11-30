"""The agent's tools: thin wrappers over the same functions the UI and CLI call.

Rule (CLAUDE.md §4): agents use the same surface as humans. Every tool here is
graph JSON, validate/compile, the launcher, the control file, or a read of what
a run wrote. Nothing reaches inside a running process, and nothing here exists
only for the agent. That same list is what a future MCP server exposes
(ROADMAP Phase 6), so it is kept free of any provider or HTTP detail.

Each tool declares a **risk**:

- ``read``: never asks. Listing, reading, validating, compiling.
- ``edit``: changes a saved graph. Asks unless the session is in ``auto``.
- ``act``: starts or stops compute. **Always asks**, whatever the autonomy level
  (ROADMAP Phase 7: "starting long runs and deleting things always ask").
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from fresnel.errors import ControlError, FresnelError, GraphError, ValidationError
from fresnel.graph.compile import compile_graph
from fresnel.graph.schema import Graph
from fresnel.graph.validate import validate
from fresnel.registry import palette
from fresnel.runtime.control import (
    ControlCommand,
    ControlFile,
    RunDirs,
    home_dir,
    list_runs,
    metrics_db,
)
from fresnel.runtime.graphstore import GraphStore

Risk = Literal["read", "edit", "act"]


class ToolError(FresnelError):
    """A tool was called wrongly. Its message goes back to the model to fix."""


@dataclass
class Workspace:
    """Where the tools read and write: the graph store, run home and metrics DB."""

    home: Path | str | None = None
    db: str = "runs.duckdb"
    store: GraphStore = field(init=False)

    def __post_init__(self) -> None:
        self.store = GraphStore(self.home)

    @property
    def root(self) -> Path:
        """The resolved home directory (``FRESNEL_HOME`` when ``home`` is None)."""
        return home_dir(self.home)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    """JSON Schema for the arguments (an object schema)."""
    risk: Risk
    fn: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        """OpenAI-style function declaration (also what OpenRouter accepts)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def call(self, ws: Workspace, args: dict[str, Any]) -> Any:
        try:
            return self.fn(ws, **args)
        except TypeError as exc:
            raise ToolError(f"bad arguments for {self.name}: {exc}") from exc


TOOLS: dict[str, Tool] = {}

PRECHECKS: dict[str, Callable[..., Any]] = {}
"""Dry runs for approval-gated tools: called with the same arguments before the
user is asked; a `ToolError` goes straight back to the model, so you are never
asked to approve a call that can only fail."""


def precheck(ws: Workspace, name: str, args: dict[str, Any]) -> None:
    check = PRECHECKS.get(name)
    if check is None:
        return
    try:
        check(ws, **args)
    except TypeError as exc:
        raise ToolError(f"bad arguments for {name}: {exc}") from exc


def tool(
    name: str, description: str, risk: Risk, /, **props: Any
) -> Callable[..., Any]:
    """Register a tool. ``props`` are JSON-schema properties; a key ending in
    ``_`` is optional (the underscore is stripped)."""

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        properties = {k.rstrip("_"): v for k, v in props.items()}
        required = [k for k in props if not k.endswith("_")]
        TOOLS[name] = Tool(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": properties,
                "required": required,
            },
            risk=risk,
            fn=fn,
        )
        return fn

    return wrap


def _str(doc: str) -> dict[str, Any]:
    return {"type": "string", "description": doc}


def _int(doc: str) -> dict[str, Any]:
    return {"type": "integer", "description": doc}


def _problems(graph: Graph) -> list[dict[str, Any]]:
    return [
        {"message": p.message, "node_id": p.node_id, "port": p.port}
        for p in validate(graph, strict=False)
    ]


def _graph(ws: Workspace, graph_id: str) -> Graph:
    try:
        return ws.store.get(graph_id)
    except GraphError as exc:
        raise ToolError(str(exc)) from exc


# -- read --------------------------------------------------------------------


@tool(
    "list_node_types",
    "Every node type you can place, with its input/output ports and params "
    "(type, default, range). Read this before building or editing a graph.",
    "read",
    category_=_str("Only this palette category, e.g. 'Training'"),
)
def list_node_types(ws: Workspace, category: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cat, nodes in palette().items():
        if category and cat.lower() != category.lower():
            continue
        out[cat] = [
            {
                "type": n["type"],
                "doc": n["doc"],
                "inputs": {k: v["type"] for k, v in n["inputs"].items()},
                "outputs": {k: v["type"] for k, v in n["outputs"].items()},
                "params": {
                    k: {
                        kk: vv
                        for kk, vv in v.items()
                        if kk in ("type", "default", "min", "max", "choices")
                    }
                    for k, v in n["params"].items()
                },
            }
            for n in nodes
        ]
    return out


@tool("list_graphs", "Saved graphs and bundled examples (id, name, size).", "read")
def list_graphs(ws: Workspace) -> list[dict[str, Any]]:
    return [
        {k: g[k] for k in ("id", "name", "nodes", "edges") if k in g}
        | {"example": bool(g.get("example"))}
        for g in ws.store.list()
    ]


@tool(
    "read_graph",
    "A graph's full JSON (nodes with params, edges as [node, port] pairs) plus "
    "its validation problems.",
    "read",
    graph_id=_str("Graph id"),
)
def read_graph(ws: Workspace, graph_id: str) -> dict[str, Any]:
    graph = _graph(ws, graph_id)
    doc = graph.to_dict()
    for node in doc["nodes"]:
        node.pop("pos", None)  # UI-only; noise for the model
    return {"graph": doc, "problems": _problems(graph)}


@tool(
    "compile_graph",
    "The Python script a graph compiles to: exactly what Run would execute.",
    "read",
    graph_id=_str("Graph id"),
)
def compile_tool(ws: Workspace, graph_id: str) -> dict[str, Any]:
    graph = _graph(ws, graph_id)
    try:
        return {"source": compile_graph(graph)}
    except (ValidationError, FresnelError) as exc:
        raise ToolError(str(exc)) from exc


@tool(
    "list_runs",
    "Runs, newest first: id, status, step, trainer.",
    "read",
    limit_=_int("Max runs to return (default 15)"),
)
def list_runs_tool(ws: Workspace, limit: int = 15) -> list[dict[str, Any]]:
    keep = ("run_id", "status", "step", "total_steps", "stage", "graph_id", "message")
    return [{k: r[k] for k in keep if k in r} for r in list_runs(ws.home)[:limit]]


@tool(
    "run_status",
    "One run's full status file (step, stage counters, message).",
    "read",
    run_id=_str("Run id"),
)
def run_status(ws: Workspace, run_id: str) -> dict[str, Any]:
    try:
        return ControlFile(run_id=run_id, home=ws.root).read_status()
    except ControlError as exc:
        raise ToolError(str(exc)) from exc


@tool(
    "run_metrics",
    "A run's metrics: latest value of every key, health alerts, and the last N "
    "points of the requested keys (default: loss).",
    "read",
    run_id=_str("Run id"),
    keys_={"type": "array", "items": {"type": "string"}, "description": "Metric keys"},
    last_=_int("Points per key (default 20)"),
)
def run_metrics(
    ws: Workspace, run_id: str, keys: list[str] | None = None, last: int = 20
) -> dict[str, Any]:
    from fresnel.runtime.health import check
    from fresnel.runtime.storage import Storage

    storage = Storage(metrics_db(ws.db, ws.home))
    try:
        with storage:
            available = storage.keys(run_id)
            wanted = keys or [k for k in available if "loss" in k][:3]
            series = {k: storage.series(run_id, k) for k in wanted if k in available}
            latest = storage.latest(run_id)
    finally:
        storage.close()
    return {
        "keys": available,
        "latest": latest,
        "series": {k: v[-last:] for k, v in series.items()},
        "alerts": [a.to_dict() for a in check(series)],
    }


@tool(
    "run_logs",
    "The last lines of a run's stdout (errors show up here).",
    "read",
    run_id=_str("Run id"),
    lines_=_int("How many lines (default 40)"),
)
def run_logs(ws: Workspace, run_id: str, lines: int = 40) -> dict[str, Any]:
    out = RunDirs.for_run(run_id, ws.home).stdout
    if not out.is_file():
        return {"lines": []}
    return {
        "lines": out.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    }


# -- edit --------------------------------------------------------------------

_OPS_DOC = (
    "Edit operations, applied in order. Each is an object with 'op' and:\n"
    "- add_node: id, type, params (optional)\n"
    "- remove_node: id (also removes its edges)\n"
    "- set_param: node, name, value (value null = back to default)\n"
    "- connect: from [node, port], to [node, port]\n"
    "- disconnect: from [node, port], to [node, port]\n"
    "- rename: name"
)


def apply_ops(graph: Graph, ops: list[dict[str, Any]]) -> Graph:
    """``graph`` with ``ops`` applied. Pure; raises ToolError on a bad op."""
    doc = graph.to_dict()
    nodes: list[dict[str, Any]] = doc["nodes"]
    edges: list[dict[str, Any]] = doc["edges"]

    def find(node_id: str) -> dict[str, Any]:
        for n in nodes:
            if n["id"] == node_id:
                return n
        raise ToolError(f"no node {node_id!r}")

    for i, op in enumerate(ops):
        kind = op.get("op")
        try:
            if kind == "add_node":
                if any(n["id"] == op["id"] for n in nodes):
                    raise ToolError(f"node id {op['id']!r} already exists")
                nodes.append(
                    {
                        "id": op["id"],
                        "type": op["type"],
                        "params": dict(op.get("params") or {}),
                    }
                )
            elif kind == "remove_node":
                find(op["id"])
                nodes[:] = [n for n in nodes if n["id"] != op["id"]]
                edges[:] = [
                    e for e in edges if op["id"] not in (e["from"][0], e["to"][0])
                ]
            elif kind == "set_param":
                params = find(op["node"]).setdefault("params", {})
                if op.get("value") is None:
                    params.pop(op["name"], None)
                else:
                    params[op["name"]] = op["value"]
            elif kind == "connect":
                edge = {"from": list(op["from"]), "to": list(op["to"])}
                find(edge["from"][0])
                find(edge["to"][0])
                if edge not in edges:
                    edges.append(edge)
            elif kind == "disconnect":
                edge = {"from": list(op["from"]), "to": list(op["to"])}
                if edge not in edges:
                    raise ToolError(f"no edge {edge['from']} -> {edge['to']}")
                edges.remove(edge)
            elif kind == "rename":
                doc["name"] = str(op["name"])
            else:
                raise ToolError(f"unknown op {kind!r}")
        except KeyError as exc:
            raise ToolError(f"ops[{i}] ({kind}): missing field {exc}") from exc

    # Place new nodes in a fresh column right of the existing ones, so the
    # user's own layout survives. An all-new graph stays at (0, 0) and the
    # canvas auto-lays it out on open (ui/src/store/layout.ts).
    placed = [n["pos"] for n in nodes if "pos" in n]
    fresh = [n for n in nodes if "pos" not in n]
    if placed and any(p != [0.0, 0.0] for p in placed):
        x = max(p[0] for p in placed) + 320
        for row, n in enumerate(fresh):
            n["pos"] = [x, 40 + row * 170]
    for n in fresh:
        n.setdefault("pos", [0, 0])
    try:
        return Graph.from_dict(doc)
    except GraphError as exc:
        raise ToolError(str(exc)) from exc


def _edited(
    ws: Workspace, graph_id: str, ops: list[dict[str, Any]], copy_from: str = ""
) -> Graph:
    """The graph `edit_graph` would save, without saving it."""
    if copy_from:
        try:
            ws.store.get(graph_id)
        except GraphError:
            pass
        else:
            raise ToolError(
                f"graph {graph_id!r} already exists; copy_from needs a new id"
            )
        source = _graph(ws, copy_from)
        base = replace(
            source, id=graph_id, name=f"{source.name} (copy)", created_at=None
        )
    else:
        try:
            base = ws.store.get(graph_id)
        except GraphError:
            base = Graph(id=graph_id, name=graph_id)
    return apply_ops(base, ops)


@tool(
    "edit_graph",
    "Change a saved graph, or create it if the id is new. Saved immediately "
    "after approval; returns the validation problems of the result. Opening an "
    "example and editing it saves your own copy. To copy a graph under a new "
    "id, pass copy_from (ops may then be empty).\n" + _OPS_DOC,
    "edit",
    graph_id=_str("Graph id (new id = new graph)"),
    copy_from_=_str("Start a NEW graph id as a copy of this graph id"),
    ops={
        "type": "array",
        "items": {"type": "object"},
        "description": "Edit operations",
    },
)
def edit_graph(
    ws: Workspace, graph_id: str, ops: list[dict[str, Any]], copy_from: str = ""
) -> dict[str, Any]:
    updated = _edited(ws, graph_id, ops, copy_from)
    try:
        saved = ws.store.save(updated)
    except GraphError as exc:
        raise ToolError(str(exc)) from exc
    return {
        "graph_id": saved.id,
        "nodes": len(saved.nodes),
        "edges": len(saved.edges),
        "problems": _problems(saved),
    }


# -- act ---------------------------------------------------------------------


@tool(
    "launch_run",
    "Compile a saved graph and start it as a background process. Returns the run id.",
    "act",
    graph_id=_str("Graph id (must validate)"),
)
def launch_run(ws: Workspace, graph_id: str) -> dict[str, Any]:
    from fresnel.runtime.launch import launch

    graph = _graph(ws, graph_id)
    try:
        run = launch(graph, home=ws.home)
    except ValidationError as exc:
        raise ToolError(str(exc)) from exc
    return run.to_dict()


@tool(
    "control_run",
    "Pause (checkpoints first), resume, or stop a run. Applied at the next step.",
    "act",
    run_id=_str("Run id"),
    command={"type": "string", "enum": ["pause", "resume", "stop"]},
)
def control_run(ws: Workspace, run_id: str, command: str) -> dict[str, Any]:
    mapping = {
        "pause": ControlCommand.PAUSE_SAFE,
        "resume": ControlCommand.RESUME,
        "stop": ControlCommand.STOP,
    }
    if command not in mapping:
        raise ToolError(f"command must be one of {sorted(mapping)}")
    if not RunDirs.for_run(run_id, ws.home).root.is_dir():
        raise ToolError(f"no run {run_id}")
    ControlFile(run_id=run_id, home=ws.root).send(mapping[command])
    return {"status": "queued", "command": command}


def result_text(value: Any, limit: int = 12_000) -> str:
    """A tool result as the text the model sees, capped so one big read can't
    flood the context."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > limit:
        text = text[:limit] + f"\n... [truncated, {len(text) - limit} more chars]"
    return text


PRECHECKS["edit_graph"] = _edited

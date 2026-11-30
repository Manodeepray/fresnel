"""Run comparison: what the Runs tab shows.

The Runs tab answers three questions about a set of runs:

1. **What is each run?** -- `summarize_run`: trainer, graph name, model, step,
   final metrics, and the checkpoint it started from (lineage).
2. **How do they differ?** -- `diff_params`: every node param that is not the
   same across the selected runs. Comparing curves is only useful once you know
   which knob moved.
3. **How did they go?** -- metric overlay, which the UI builds from the existing
   per-run `GET /runs/{id}/metrics`; nothing extra is needed here.

Everything is read from each run's directory (`graph.json`, `status.json`) plus
the shared DuckDB file. A run's directory is the record of the run; there is no
separate experiments table to keep in sync. Torch-free, so the API can import it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fresnel.runtime.control import RunDirs, latest_run, list_runs, metrics_db
from fresnel.runtime.meta import read_meta

#: Node types whose params name the checkpoint a run starts from.
CHECKPOINT_SOURCES = {"models.from_checkpoint": "path"}

#: Metrics surfaced as table columns when a run logged them.
SUMMARY_KEYS = (
    "loss",
    "val_loss",
    "val_accuracy",
    "reward/mean",
    "rewards/margin",
    "kl",
)


def _load_graph(dirs: RunDirs) -> dict[str, Any] | None:
    try:
        data: dict[str, Any] = json.loads(dirs.graph.read_text(encoding="utf-8"))
        return data
    except (OSError, json.JSONDecodeError):
        return None


def parent_of(
    graph: dict[str, Any], started: float | None, home: Path | str | None = None
) -> str | None:
    """The run id this run's model was loaded from, if any.

    `run:<id>` refs name it directly. `run:latest-<trainer>` refs are resolved
    the way the run itself resolved them: the newest matching run whose final
    checkpoint existed *before this run started*.
    """
    for node in graph.get("nodes", []):
        key = CHECKPOINT_SOURCES.get(str(node.get("type")))
        if key is None:
            continue
        path = str(node.get("params", {}).get(key, ""))
        if path.startswith("run:"):
            ref = path[4:].partition("/")[0]
            if not ref.startswith("latest"):
                return ref
            try:
                return latest_run(ref, home, before=started)
            except FileNotFoundError:
                return None
        # A plain path inside some run's checkpoints dir: .../runs/<id>/checkpoints/x.pt
        parts = Path(path).parts
        if len(parts) >= 3 and parts[-2] == "checkpoints":
            return parts[-3]
    return None


def summarize_run(
    entry: dict[str, Any],
    home: Path | str | None = None,
    latest: dict[str, float] | None = None,
) -> dict[str, Any]:
    """One row of the Runs table. `entry` is a `list_runs()` item."""
    run_id = str(entry["run_id"])
    dirs = RunDirs.for_run(run_id, home)
    graph = _load_graph(dirs) or {}
    nodes = graph.get("nodes", [])
    # A multi-stage run lists every trainer: "train.sft → train.grpo".
    trainers = [
        str(n["type"]) for n in nodes if str(n.get("type", "")).startswith("train.")
    ]
    trainer = " → ".join(trainers) if trainers else None
    model = next(
        (str(n["type"]) for n in nodes if str(n.get("type", "")).startswith("models.")),
        None,
    )
    started = dirs.graph.stat().st_mtime if dirs.graph.is_file() else None
    metrics = {k: v for k, v in (latest or {}).items() if k in SUMMARY_KEYS}
    return {
        "run_id": run_id,
        "status": entry.get("status", "unknown"),
        "step": entry.get("step"),
        "total_steps": entry.get("total_steps"),
        "updated_at": entry.get("updated_at"),
        "started_at": started,
        "graph_id": graph.get("id"),
        "graph_name": graph.get("name"),
        "trainer": trainer,
        "model": model,
        "parent": parent_of(graph, started, home) if graph else None,
        "metrics": metrics,
        # User-written: tags, notes, archived (`fresnel/runtime/meta.py`).
        **{k: v for k, v in read_meta(run_id, home).items() if k != "updated_at"},
    }


def summarize_runs(
    home: Path | str | None = None, db: str | Path | None = "runs.duckdb"
) -> list[dict[str, Any]]:
    """Every run, newest first, with the latest value of each summary metric.

    `db=None` skips metrics (no duckdb needed). A missing or locked database
    yields rows without metrics rather than an error: the table is still useful.
    """
    entries = list_runs(home)
    latest: dict[str, dict[str, float]] = {}
    if db is not None and metrics_db(db, home).is_file():
        try:
            from fresnel.runtime.storage import Storage

            storage = Storage(metrics_db(db, home))
            with storage:
                for e in entries:
                    latest[str(e["run_id"])] = storage.latest(str(e["run_id"]))
        except Exception:
            latest = {}
    return [summarize_run(e, home, latest.get(str(e["run_id"]))) for e in entries]


def _flat_params(graph: dict[str, Any]) -> dict[str, Any]:
    """`{"<node id>.<param>": value}` plus `"<node id>": type` for each node."""
    out: dict[str, Any] = {}
    for node in graph.get("nodes", []):
        nid = str(node.get("id"))
        out[f"{nid}"] = node.get("type")
        for k, v in (node.get("params") or {}).items():
            out[f"{nid}.{k}"] = v
    return out


def diff_params(
    run_ids: Sequence[str], home: Path | str | None = None
) -> dict[str, Any]:
    """Node params that differ across `run_ids`.

    Nodes are matched by node id, which is stable when a graph is edited and
    re-run -- the common case ("same graph, lr changed"). A param absent from a
    run shows as `None` for that run.
    """
    flat = {}
    for rid in run_ids:
        graph = _load_graph(RunDirs.for_run(rid, home))
        flat[rid] = _flat_params(graph) if graph else {}
    keys = sorted({k for f in flat.values() for k in f})
    rows = []
    same = 0
    for key in keys:
        values = [flat[rid].get(key) for rid in run_ids]
        if all(v == values[0] for v in values):
            same += 1
            continue
        rows.append({"key": key, "values": values})
    return {"run_ids": list(run_ids), "rows": rows, "same": same}


__all__ = [
    "diff_params",
    "parent_of",
    "summarize_run",
    "summarize_runs",
]

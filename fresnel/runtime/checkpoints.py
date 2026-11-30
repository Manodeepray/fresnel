"""Find and load saved checkpoints by `run:` ref. Shared by the API and the agent.

Listing is torch-free (it only globs files and reads `graph.json`). Loading
imports torch lazily and keeps a small cache keyed by (path, mtime, device), so
the Inspector tab and the agent asking about the same checkpoint load it once.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from fresnel.errors import FresnelError
from fresnel.runtime.control import home_dir

REF = re.compile(r"^run:[A-Za-z0-9_\-]+(/[A-Za-z0-9_\-]+)?$")
_lock = threading.Lock()
_models: dict[tuple[str, float, str], Any] = {}  # (path, mtime, device) -> adapter


class CheckpointError(FresnelError):
    """A bad or missing checkpoint ref."""


def graph_summary(run_dir: Path) -> tuple[str, str]:
    """(graph name, first trainer type) of a run, or blanks if unreadable."""
    try:
        g = json.loads((run_dir / "graph.json").read_text())
    except (OSError, ValueError):
        return "", ""
    trainer = next(
        (n["type"] for n in g.get("nodes", []) if n["type"].startswith("train.")), ""
    )
    return g.get("name", ""), trainer


def list_checkpoints(home: Path | str | None = None) -> list[dict[str, Any]]:
    """Every checkpoint under the FRESNEL home, newest first."""
    out = []
    for ck in (home_dir(home) / "runs").glob("*/checkpoints/*.pt"):
        run_dir = ck.parent.parent
        name, trainer = graph_summary(run_dir)
        out.append(
            {
                "ref": f"run:{run_dir.name}/{ck.stem}",
                "run_id": run_dir.name,
                "tag": ck.stem,
                "graph_name": name,
                "trainer": trainer,
                "mtime": ck.stat().st_mtime,
            }
        )
    return sorted(out, key=lambda c: -c["mtime"])


def checkpoint_path(ref: str, home: Path | str | None = None) -> Path:
    """Resolve a `run:<run_id>[/<tag>]` ref. Raw paths are refused on purpose,
    so a request (or a model) cannot point FRESNEL at an arbitrary file."""
    if not REF.match(ref):
        raise CheckpointError("checkpoint must look like run:<run_id>[/<tag>]")
    from fresnel.runtime.control import resolve_run_ref

    path = Path(resolve_run_ref(ref, home))
    if not path.is_file():
        raise CheckpointError(f"no checkpoint at {ref}")
    return path


def load_model(ref: str, device: str = "cpu", home: Path | str | None = None) -> Any:
    """The Inspector adapter for a checkpoint, cached."""
    from fresnel.inspector import load

    path = checkpoint_path(ref, home)
    key = (str(path), path.stat().st_mtime, device)
    with _lock:
        if key not in _models:
            if len(_models) > 8:
                _models.clear()
            _models[key] = load(str(path), device=device)
        return _models[key]

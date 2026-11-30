"""Run metadata the *user* writes: tags, notes, archived. And deleting a run.

Everything the trainer writes about a run (status, metrics, checkpoints) is
the run's record and is never edited. What a person adds afterwards ("this one
diverged because lr was 3e-3", tag `baseline`) lives beside it in
`<run>/meta.json`, so it travels with the run directory and survives a DuckDB
rebuild. Torch-free.

Archive is the soft delete: the Runs tab hides archived runs unless asked.
`delete_run` is the hard one -- run directory plus its DuckDB rows -- and
refuses a run that is still alive.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from fresnel.errors import ControlError
from fresnel.runtime.control import RunDirs, _atomic_write, metrics_db

META_FILE = "meta.json"
LIVE = {"starting", "running", "paused", "stopping"}


def _path(run_id: str, home: Path | str | None) -> Path:
    dirs = RunDirs.for_run(run_id, home)
    if not dirs.root.is_dir():
        raise FileNotFoundError(f"no run {run_id}")
    return dirs.root / META_FILE


def read_meta(run_id: str, home: Path | str | None = None) -> dict[str, Any]:
    """`{"tags": [...], "notes": str, "archived": bool}`; defaults if never set."""
    out: dict[str, Any] = {"tags": [], "notes": "", "archived": False}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        out.update(json.loads(_path(run_id, home).read_text(encoding="utf-8")))
    return out


def update_meta(
    run_id: str,
    home: Path | str | None = None,
    *,
    tags: list[str] | None = None,
    notes: str | None = None,
    archived: bool | None = None,
) -> dict[str, Any]:
    """Change only the fields given. Tags are trimmed, de-duplicated, ordered."""
    path = _path(run_id, home)
    meta = read_meta(run_id, home)
    if tags is not None:
        meta["tags"] = sorted({t.strip() for t in tags if t.strip()})
    if notes is not None:
        meta["notes"] = notes
    if archived is not None:
        meta["archived"] = archived
    meta["updated_at"] = time.time()
    _atomic_write(path, json.dumps(meta, indent=2))
    return meta


def delete_run(
    run_id: str, home: Path | str | None = None, db: str | Path | None = "runs.duckdb"
) -> None:
    """Delete a finished run: its directory and its metric rows. Irreversible."""
    dirs = RunDirs.for_run(run_id, home)
    if not dirs.root.is_dir():
        raise FileNotFoundError(f"no run {run_id}")
    try:
        status: dict[str, Any] = json.loads(dirs.status.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        status = {}
    if status.get("status") in LIVE:
        pid = status.get("pid")
        from fresnel.runtime.launch import is_alive

        if pid is None or is_alive(int(pid)):
            raise ControlError(
                f"run {run_id} is {status['status']}; stop it before deleting"
            )
    if db is not None and metrics_db(db, home).is_file():
        from fresnel.runtime.storage import Storage

        Storage(metrics_db(db, home)).delete_run(run_id)
    shutil.rmtree(dirs.root)


__all__ = ["delete_run", "read_meta", "update_meta"]

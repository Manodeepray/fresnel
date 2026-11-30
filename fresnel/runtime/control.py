"""The run control channel: pause, resume, stop, checkpoint.

Deliberately a polled file rather than a message broker. FRESNEL's
zero-infrastructure promise means `pip install fresnel` and a training script
must be enough -- no Redis, no Postgres, no Docker. A JSON file written by the
API and read by the loop is unglamorous and completely sufficient at the one
command-per-human-decision rate this actually sees.

Two invariants this module exists to uphold:

* **Commands are applied at step boundaries only.** Never mid-backward. That is
  the entire reason a pause is safe and a checkpoint is consistent.
* **Every state change checkpoints first.** Pause included. A paused run must be
  immediately usable for evaluation and intervention, which is only true if the
  weights are on disk.

A paused run keeps its process alive and blocks in the poll loop rather than
exiting. Pause is not stop: the model stays resident, so resuming is instant and
the paused state can be inspected without a reload.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from fresnel.errors import ControlError

FRESNEL_HOME = Path(os.environ.get("FRESNEL_HOME", ".fresnel")).resolve()
"""Root for runs, graphs and the metrics database. Resolved to an absolute path
at import, so a process started from another directory -- a run, the API, an
SSH session -- still finds the same files. `launch` passes it to every run."""

METRICS_DB = "runs.duckdb"


def metrics_db(path: str | Path = METRICS_DB, home: Path | str | None = None) -> Path:
    """Where a metrics database lives. Relative paths are relative to the
    FRESNEL home, not the working directory: the trainer, the API and the CLI
    may each start somewhere else, and must all open the same file."""
    p = Path(path)
    if p.is_absolute():
        return p
    return home_dir(home) / p


def home_dir(home: Path | str | None = None) -> Path:
    """`home` if given, else the module's `FRESNEL_HOME` *at call time*, so a
    caller that re-points it (`fresnel serve --home`) is seen everywhere."""
    return (Path(home) if home is not None else FRESNEL_HOME).resolve()


class ControlCommand(StrEnum):
    """What the UI or CLI can ask a running loop to do."""

    PAUSE_SAFE = "pause_safe"
    """Finish the current step, checkpoint, then hold."""

    PAUSE_FORCE = "pause_force"
    """Hold at the next step boundary without finishing the interval's work."""

    RESUME = "resume"
    STOP = "stop"
    """Checkpoint and exit cleanly."""

    CHECKPOINT = "checkpoint"
    """Checkpoint and keep running."""


class RunStatus(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    """Ended early by an explicit stop. Distinct from `FINISHED`, which means
    the run reached its step count, and from `PAUSED`, which means it is still
    resident and resumable."""
    FINISHED = "finished"
    FAILED = "failed"


def new_run_id() -> str:
    """A short, sortable-ish run id. Time prefix so `ls` is chronological."""
    return f"{int(time.time()):x}-{uuid.uuid4().hex[:8]}"


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temp file and `os.replace`.

    The control file is read by one process while written by another. A partial
    write would hand the training loop truncated JSON, so the swap has to be
    atomic -- `os.replace` is, within a filesystem.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(slots=True)
class RunDirs:
    """The on-disk layout of one run.

    Everything about a run lives in one directory: the graph it came from, the
    script that was generated, the control and status files, checkpoints, logs
    and artifacts. One directory to inspect, archive, or delete.
    """

    run_id: str
    root: Path

    @classmethod
    def for_run(cls, run_id: str, home: Path | str | None = None) -> RunDirs:
        base = Path(home) if home is not None else FRESNEL_HOME
        return cls(run_id=run_id, root=base / "runs" / run_id)

    @property
    def graph(self) -> Path:
        return self.root / "graph.json"

    @property
    def script(self) -> Path:
        return self.root / "run.py"

    @property
    def control(self) -> Path:
        return self.root / "control.json"

    @property
    def status(self) -> Path:
        return self.root / "status.json"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def stdout(self) -> Path:
        return self.root / "stdout.log"

    def ensure(self) -> RunDirs:
        for d in (self.root, self.checkpoints, self.artifacts):
            d.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(slots=True)
class ControlFile:
    """Polled control channel for one run.

    Constructed with no arguments in generated scripts -- it picks up the run id
    from `FRESNEL_RUN_ID` when the API launched the script, and mints a fresh one
    when a human runs the script directly. That is what lets the same file work
    both ways.
    """

    run_id: str = ""
    home: Path | None = None
    poll_interval: float = 0.25
    dirs: RunDirs = field(init=False)
    _seq: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = os.environ.get("FRESNEL_RUN_ID") or new_run_id()
        self.dirs = RunDirs.for_run(self.run_id, self.home).ensure()

    # -- writer side (API / CLI) ---------------------------------------------

    def send(self, command: ControlCommand | str, **payload: Any) -> None:
        """Queue a command for the loop to pick up at its next step boundary."""
        cmd = ControlCommand(command)
        self._seq += 1
        _atomic_write(
            self.dirs.control,
            json.dumps(
                {"seq": self._seq, "command": str(cmd), "at": time.time(), **payload}
            ),
        )

    # -- reader side (training loop) -----------------------------------------

    def poll(self) -> tuple[ControlCommand, dict[str, Any]] | None:
        """Read a pending command, consuming it. `None` if there is none.

        Consumes by deleting the file, so a command is acted on exactly once.
        A malformed or partially written file is treated as no command rather
        than an error: the writer will retry, and crashing a training run over a
        bad control file would violate the silent-failure invariant.
        """
        path = self.dirs.control
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        try:
            cmd = ControlCommand(raw["command"])
        except (KeyError, ValueError):
            path.unlink(missing_ok=True)
            return None

        path.unlink(missing_ok=True)
        return cmd, raw

    def wait_while_paused(
        self, on_state: Any = None
    ) -> tuple[ControlCommand, dict[str, Any]]:
        """Block until a command arrives that ends the pause.

        Returns the command that released it: `RESUME` or `STOP`. Blocking in a
        poll loop rather than exiting is what keeps the model resident on the
        device, so resume is instant.
        """
        while True:
            result = self.poll()
            if result is not None:
                cmd, payload = result
                if cmd in (ControlCommand.RESUME, ControlCommand.STOP):
                    return cmd, payload
                if on_state is not None:
                    on_state(cmd, payload)
            time.sleep(self.poll_interval)

    # -- status --------------------------------------------------------------

    def write_status(
        self,
        status: RunStatus | str,
        *,
        step: int | None = None,
        total_steps: int | None = None,
        loss: float | None = None,
        message: str = "",
        **extra: Any,
    ) -> None:
        """Publish run state for the API and UI to read."""
        _atomic_write(
            self.dirs.status,
            json.dumps(
                {
                    "run_id": self.run_id,
                    "status": str(RunStatus(status)),
                    "step": step,
                    "total_steps": total_steps,
                    "loss": loss,
                    "message": message,
                    "pid": os.getpid(),
                    "updated_at": time.time(),
                    **extra,
                },
                indent=2,
            ),
        )

    def read_status(self) -> dict[str, Any]:
        try:
            data = json.loads(self.dirs.status.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ControlError(f"no readable status for run {self.run_id}") from exc
        if not isinstance(data, dict):
            raise ControlError(f"malformed status for run {self.run_id}")
        return data


class NullControl:
    """A control channel that never has anything to say.

    For an ejected script someone wants to run bare, and for tests. Keeps the
    training loop free of `if control is not None` branches.
    """

    run_id = ""

    def __init__(self, run_id: str = "") -> None:
        self.run_id = run_id or new_run_id()
        self.dirs = RunDirs.for_run(self.run_id).ensure()

    def poll(self) -> None:
        return None

    def wait_while_paused(
        self, on_state: Any = None
    ) -> tuple[ControlCommand, dict[str, Any]]:
        return ControlCommand.RESUME, {}

    def write_status(self, status: RunStatus | str, **kwargs: Any) -> None:
        return None

    def send(self, command: ControlCommand | str, **payload: Any) -> None:
        return None


def list_runs(home: Path | str | None = None) -> list[dict[str, Any]]:
    """Every run on disk, newest first. Backs the experiment orchestrator."""
    base = Path(home) if home is not None else FRESNEL_HOME
    runs_dir = base / "runs"
    if not runs_dir.is_dir():
        return []

    out: list[dict[str, Any]] = []
    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        entry: dict[str, Any] = {"run_id": d.name, "path": str(d)}
        try:
            entry.update(json.loads((d / "status.json").read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            entry["status"] = "unknown"
        out.append(entry)

    out.sort(key=lambda e: e.get("updated_at") or 0, reverse=True)
    return out


# -- checkpoint refs -----------------------------------------------------------


def resolve_run_ref(
    path: str, home: Path | str | None = None, *, before: float | None = None
) -> str:
    """Turn `run:<id>[/<tag>]` into a checkpoint path; pass real paths through.

    `run:latest` is the newest run with a final checkpoint; `run:latest-sft` the
    newest whose graph has a `train.sft` node. `before` (a unix time) restricts
    the search to checkpoints written before it -- that is how lineage answers
    "which run did this run start from" after newer runs exist.
    """
    if not path.startswith("run:"):
        return path
    ref = path[4:]
    run_id, _, tag = ref.partition("/")
    want = ""
    if run_id.startswith("latest"):
        want = run_id.partition("-")[2]
        run_id = latest_run(run_id, home, before=before)
    checkpoints = RunDirs.for_run(run_id, home).checkpoints
    # In a multi-stage run, `run:latest-sft` means the model as SFT left it,
    # not the run's overall final (which later stages trained further).
    staged = checkpoints / f"{want}_final.pt"
    if want and not tag and staged.is_file():
        return str(staged)
    return str(checkpoints / f"{tag or 'final'}.pt")


def latest_run(
    selector: str, home: Path | str | None = None, *, before: float | None = None
) -> str:
    """The run id `run:<selector>` points at (`latest` or `latest-<trainer>`)."""
    base = (Path(home) if home is not None else FRESNEL_HOME) / "runs"
    want = selector.partition("-")[2]
    found = []
    for final in base.glob("*/checkpoints/final.pt"):
        mtime = final.stat().st_mtime
        if before is not None and mtime >= before:
            continue
        graph = final.parent.parent / "graph.json"
        if want and (not graph.is_file() or f'"train.{want}"' not in graph.read_text()):
            continue
        found.append((mtime, final.parent.parent.name))
    if not found:
        raise FileNotFoundError(f"no run matches run:{selector} under {base}")
    return max(found)[1]

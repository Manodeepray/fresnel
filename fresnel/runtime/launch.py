"""Launching a graph as a real process.

This module is where FRESNEL's central architectural claim becomes literal:
there is no graph interpreter. `launch` compiles the graph to a script, writes it
into the run directory, and starts it with `subprocess.Popen`. The UI and the
CLI both come through here, so a run started by clicking and a run started by
typing are the same run executing the same file.

Three properties fall out of that, none of which needed extra machinery:

* **Eject is free.** The script is already on disk, next to its own checkpoints.
* **Headless is the default.** `start_new_session=True` detaches the child into
  its own session, so it is not in the UI's process group and survives the UI
  closing, a terminal hangup, or an SSH disconnect.
* **UI and script runs cannot drift.** There is one code path to drift from.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from fresnel.graph.compile import compile_graph
from fresnel.graph.schema import Graph
from fresnel.runtime.control import (
    ControlFile,
    RunDirs,
    RunStatus,
    home_dir,
    new_run_id,
)


@dataclass(slots=True)
class LaunchedRun:
    """A run that has been started."""

    run_id: str
    pid: int
    dirs: RunDirs
    script: Path

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "pid": self.pid,
            "dir": str(self.dirs.root),
            "script": str(self.script),
        }


def prepare(
    graph: Graph,
    *,
    run_id: str | None = None,
    home: Path | str | None = None,
    control: bool = True,
) -> tuple[str, RunDirs, Path]:
    """Compile a graph into a fresh run directory without starting it.

    Separate from `launch` so the API can show a user the exact script that is
    about to run, and so tests can check compilation without spawning anything.
    """
    from fresnel.runtime.plugins import enable

    enable(home)  # plugin nodes must be registered before compiling
    rid = run_id or new_run_id()
    dirs = RunDirs.for_run(rid, home).ensure()

    graph.save(dirs.graph)
    source = compile_graph(graph, run_id=rid, control=control)
    dirs.script.write_text(source, encoding="utf-8")

    ControlFile(run_id=rid, home=Path(home) if home else None).write_status(
        RunStatus.STARTING, message="compiled; not yet started"
    )
    return rid, dirs, dirs.script


def launch(
    graph: Graph,
    *,
    run_id: str | None = None,
    home: Path | str | None = None,
    python: str | None = None,
    env: dict[str, str] | None = None,
) -> LaunchedRun:
    """Compile `graph` and start it as a detached subprocess."""
    rid, dirs, script = prepare(graph, run_id=run_id, home=home)

    child_env = dict(os.environ)
    child_env["FRESNEL_RUN_ID"] = rid
    # Always absolute: the child resolves `runs.duckdb` and `run:` refs against
    # it, and must agree with the API whatever directory either started in.
    child_env["FRESNEL_HOME"] = str(home_dir(home))
    # Unbuffered, so `fresnel logs -f` shows progress as it happens rather than
    # in 8 KB bursts.
    child_env["PYTHONUNBUFFERED"] = "1"
    # Plugin nodes compile to `import fresnel_plugins.<name>`; put them in reach.
    from fresnel.runtime.plugins import pythonpath

    child_env["PYTHONPATH"] = pythonpath(home)
    if env:
        child_env.update(env)

    log = dirs.stdout.open("a", encoding="utf-8")
    process = subprocess.Popen(
        [python or sys.executable, str(script)],
        cwd=str(Path.cwd()),
        env=child_env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    return LaunchedRun(run_id=rid, pid=process.pid, dirs=dirs, script=script)


def is_alive(pid: int) -> bool:
    """Whether a process is still actually running.

    Signal 0 performs the existence and permission checks without delivering
    anything -- the usual way to ask "is this pid still there". On its own that
    is not enough here: the launching process never waits on its children, so a
    finished run stays a **zombie** until its parent exits, and signal 0
    succeeds against a zombie. The API would then report a completed run as
    still alive.

    So on Linux the process state is checked too. Everywhere else, signal 0 is
    all there is, and the caller should fall back to the run's recorded status.
    """
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Someone else's process -- it exists, and it is not our zombie.
        return True

    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True

    # Field 3 is the state code, after `comm`, which may itself contain spaces
    # inside parentheses -- so split from the closing paren, not from the start.
    _, _, rest = stat.rpartition(")")
    state = rest.split()[0] if rest.split() else ""
    return state not in {"Z", "X", "x"}


def reap_finished(pids: list[int]) -> None:
    """Clear zombies for runs that have exited.

    Called by the API when it lists runs. `waitpid` with `WNOHANG` returns
    immediately for a child that is still running, so this never blocks.
    """
    for pid in pids:
        # Not our child, or already reaped: both are fine.
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, os.WNOHANG)

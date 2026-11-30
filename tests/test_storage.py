"""Storage must be shareable between a live run and the API.

DuckDB lets one *process* hold a database file at a time. Regression: the
training process held its connection for the whole run, so the API could not
read metrics or artifacts until the run ended -- the UI showed "unknown" and
every live read failed with a lock error.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from fresnel.runtime.events import StepEvent
from fresnel.runtime.storage import Storage


def test_connection_is_released_after_each_operation(tmp_path: Path) -> None:
    s = Storage(tmp_path / "m.duckdb", buffer=1)
    s.log_event(StepEvent(wall_time=0.0, step=1, metrics={"loss": 1.0}, run_id="r"))
    assert s._conn is None
    assert s.series("r", "loss") == [(1, 1.0)]
    assert s._conn is None


def test_with_block_holds_one_connection(tmp_path: Path) -> None:
    s = Storage(tmp_path / "m.duckdb")
    with s:
        conn = s.connect()
        s.keys("r")
        assert s._conn is conn  # not released mid-block
    assert s._conn is None


def test_another_process_can_read_while_a_writer_is_mid_run(tmp_path: Path) -> None:
    db = tmp_path / "m.duckdb"
    writer = Storage(db, buffer=1)
    writer.record_run("r", total_steps=10)
    for step in range(1, 6):
        writer.log_event(
            StepEvent(
                wall_time=0.0, step=step, metrics={"loss": 1.0 / step}, run_id="r"
            )
        )
    # The writer object is still alive (as in a running trainer); a separate
    # process -- like the API -- must still be able to open and read the file.
    code = textwrap.dedent(
        f"""
        from fresnel.runtime.storage import Storage
        print(len(Storage({str(db)!r}).series("r", "loss")))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "5"
    writer.close()

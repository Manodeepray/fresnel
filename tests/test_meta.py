"""Run metadata (tags / notes / archive) and deletion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fresnel.errors import ControlError
from fresnel.runtime.compare import summarize_runs
from fresnel.runtime.meta import delete_run, read_meta, update_meta


def make_run(
    home: Path, run_id: str, status: str = "finished", pid: int | None = None
) -> Path:
    root = home / "runs" / run_id
    root.mkdir(parents=True)
    (root / "status.json").write_text(
        json.dumps({"run_id": run_id, "status": status, "pid": pid})
    )
    return root


def test_meta_defaults_and_partial_update(tmp_path: Path) -> None:
    make_run(tmp_path, "r1")
    assert read_meta("r1", tmp_path) == {"tags": [], "notes": "", "archived": False}
    update_meta("r1", tmp_path, tags=[" b", "a", "a", ""])
    update_meta("r1", tmp_path, notes="lr too high")
    m = read_meta("r1", tmp_path)
    assert (
        m["tags"] == ["a", "b"]
        and m["notes"] == "lr too high"
        and m["archived"] is False
    )


def test_summary_carries_meta(tmp_path: Path) -> None:
    make_run(tmp_path, "r1")
    update_meta("r1", tmp_path, archived=True, tags=["baseline"])
    row = summarize_runs(tmp_path, db=None)[0]
    assert row["archived"] is True and row["tags"] == ["baseline"]


def test_delete_finished_run(tmp_path: Path) -> None:
    root = make_run(tmp_path, "r1")
    delete_run("r1", tmp_path, db=None)
    assert not root.exists()
    with pytest.raises(FileNotFoundError):
        delete_run("r1", tmp_path, db=None)


def test_delete_refuses_live_run(tmp_path: Path) -> None:
    import os

    make_run(tmp_path, "r1", status="running", pid=os.getpid())
    with pytest.raises(ControlError):
        delete_run("r1", tmp_path, db=None)


def test_delete_allows_dead_running_run(tmp_path: Path) -> None:
    # status says running but the process is gone (crash, reboot): deletable.
    make_run(tmp_path, "r1", status="running", pid=2**22 + 12345)
    delete_run("r1", tmp_path, db=None)


def test_delete_removes_metric_rows(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from fresnel.runtime.events import StepEvent
    from fresnel.runtime.storage import Storage

    make_run(tmp_path, "r1")
    db = tmp_path / "runs.duckdb"
    s = Storage(db, buffer=1)
    s.log_event(StepEvent(wall_time=0.0, step=1, metrics={"loss": 1.0}, run_id="r1"))
    delete_run("r1", tmp_path, db=db)
    assert Storage(db).series("r1", "loss") == []


def test_api_meta_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.main import app
    from fresnel.runtime import control

    monkeypatch.setattr(control, "FRESNEL_HOME", tmp_path)
    make_run(tmp_path, "r1")
    c = TestClient(app)
    assert (
        c.patch("/compare/runs/r1/meta", json={"notes": "hi"}).json()["notes"] == "hi"
    )
    assert c.patch("/compare/runs/nope/meta", json={}).status_code == 404
    assert c.delete("/compare/runs/..%2Fx").status_code in (400, 404)
    assert c.delete("/compare/runs/r1?db=" + str(tmp_path / "none.duckdb")).json() == {
        "deleted": "r1"
    }

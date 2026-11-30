"""`fresnel serve`: one port, loopback by default, token when exposed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api.serve import create_app
from fresnel.cli import _run_ended, _tail
from fresnel.runtime.control import RunDirs, metrics_db


def test_api_is_mounted_under_api_prefix(tmp_path: Path) -> None:
    c = TestClient(create_app(ui_dist=tmp_path), base_url="http://localhost")
    assert c.get("/api/health").status_code == 200
    assert "not built" in c.get("/").text


def test_built_ui_is_served(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<html>fresnel ui</html>")
    c = TestClient(create_app(ui_dist=tmp_path), base_url="http://localhost")
    assert "fresnel ui" in c.get("/").text


def test_loopback_rejects_foreign_host_header(tmp_path: Path) -> None:
    # DNS rebinding: evil.example resolving to 127.0.0.1.
    c = TestClient(create_app(ui_dist=tmp_path), base_url="http://evil.example")
    assert c.get("/api/health").status_code == 400


def test_token_required_when_set(tmp_path: Path) -> None:
    app = create_app(token="s3cret", loopback=False, ui_dist=tmp_path)
    c = TestClient(app, base_url="http://gpu-box")
    assert c.get("/api/health").status_code == 401
    assert c.get("/api/health?token=wrong").status_code == 401
    assert (
        c.get("/api/health", headers={"Authorization": "Bearer s3cret"}).status_code
        == 200
    )


def test_token_in_url_sets_cookie_and_redirects(tmp_path: Path) -> None:
    c = TestClient(
        create_app(token="s3cret", loopback=False, ui_dist=tmp_path),
        base_url="http://gpu-box",
    )
    r = c.get("/?token=s3cret&tab=runs", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/?tab=runs"
    assert "s3cret" not in r.headers["location"]
    assert c.get("/api/health").status_code == 200  # cookie now carried


def test_websocket_without_token_is_closed(tmp_path: Path) -> None:
    c = TestClient(
        create_app(token="s3cret", loopback=False, ui_dist=tmp_path),
        base_url="http://gpu-box",
    )
    with pytest.raises(WebSocketDisconnect), c.websocket_connect("/api/ws/runs/x"):
        pass


def test_metrics_db_is_relative_to_home_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert metrics_db("runs.duckdb", tmp_path / "h") == (tmp_path / "h" / "runs.duckdb")
    assert metrics_db(tmp_path / "abs.duckdb") == tmp_path / "abs.duckdb"


def test_follow_returns_when_run_ends(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dirs = RunDirs.for_run("r1", tmp_path).ensure()
    dirs.stdout.write_text("step 1\nstep 2\n")
    dirs.status.write_text(json.dumps({"status": "finished"}))
    _tail(
        dirs.stdout, follow=True, lines=-1, done=_run_ended(dirs, None)
    )  # must not hang
    assert "step 2" in capsys.readouterr().out

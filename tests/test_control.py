"""The control channel and run directory layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fresnel.errors import ControlError
from fresnel.runtime.control import (
    ControlCommand,
    ControlFile,
    NullControl,
    RunDirs,
    RunStatus,
    list_runs,
    new_run_id,
)


@pytest.fixture
def control(tmp_path: Path) -> ControlFile:
    return ControlFile(run_id="test-run", home=tmp_path)


class TestRunDirs:
    def test_everything_about_a_run_lives_in_one_directory(
        self, tmp_path: Path
    ) -> None:
        """One directory to inspect, archive or delete."""
        dirs = RunDirs.for_run("abc", tmp_path).ensure()
        assert dirs.root.is_dir()
        assert dirs.checkpoints.is_dir()
        assert dirs.artifacts.is_dir()
        for path in (dirs.graph, dirs.script, dirs.control, dirs.status, dirs.stdout):
            assert path.parent == dirs.root

    def test_ensure_is_idempotent(self, tmp_path: Path) -> None:
        RunDirs.for_run("abc", tmp_path).ensure()
        RunDirs.for_run("abc", tmp_path).ensure()


class TestCommandRoundTrip:
    def test_send_then_poll(self, control: ControlFile) -> None:
        control.send(ControlCommand.PAUSE_SAFE)
        result = control.poll()
        assert result is not None
        assert result[0] is ControlCommand.PAUSE_SAFE

    def test_a_command_is_consumed_exactly_once(self, control: ControlFile) -> None:
        """Otherwise one pause click would pause at every subsequent step."""
        control.send(ControlCommand.PAUSE_SAFE)
        assert control.poll() is not None
        assert control.poll() is None

    def test_poll_with_no_command_returns_none(self, control: ControlFile) -> None:
        assert control.poll() is None

    def test_payload_survives(self, control: ControlFile) -> None:
        control.send(ControlCommand.CHECKPOINT, tag="manual")
        result = control.poll()
        assert result is not None
        assert result[1]["tag"] == "manual"


class TestMalformedControlFile:
    def test_truncated_json_is_treated_as_no_command(
        self, control: ControlFile
    ) -> None:
        """A partial write must not crash a training run.

        The file is written by one process and read by another. Raising here
        would violate the silent-failure invariant over something the writer
        will retry anyway.
        """
        control.dirs.control.write_text('{"command": "pau')
        assert control.poll() is None

    def test_unknown_command_is_discarded(self, control: ControlFile) -> None:
        control.dirs.control.write_text(json.dumps({"command": "self_destruct"}))
        assert control.poll() is None
        assert not control.dirs.control.exists()

    def test_atomic_write_leaves_no_temp_files(self, control: ControlFile) -> None:
        for _ in range(5):
            control.send(ControlCommand.RESUME)
            control.poll()
        leftovers = list(control.dirs.root.glob(".tmp-*"))
        assert leftovers == []


class TestStatus:
    def test_write_then_read(self, control: ControlFile) -> None:
        control.write_status(RunStatus.RUNNING, step=42, total_steps=100, loss=1.5)
        status = control.read_status()
        assert status["status"] == "running"
        assert status["step"] == 42
        assert status["pid"] > 0

    def test_reading_a_missing_status_raises(self, tmp_path: Path) -> None:
        control = ControlFile(run_id="nope", home=tmp_path)
        with pytest.raises(ControlError):
            control.read_status()

    def test_stopped_is_distinct_from_paused_and_finished(self) -> None:
        """Three different end states that mean different things.

        `paused` is resumable and still resident, `stopped` ended early by
        request, `finished` reached its step count. Collapsing them loses the
        information the orchestrator needs.
        """
        assert len({RunStatus.PAUSED, RunStatus.STOPPED, RunStatus.FINISHED}) == 3


class TestListRuns:
    def test_empty_when_nothing_has_run(self, tmp_path: Path) -> None:
        assert list_runs(tmp_path) == []

    def test_lists_runs_newest_first(self, tmp_path: Path) -> None:
        for i, run_id in enumerate(["old", "new"]):
            control = ControlFile(run_id=run_id, home=tmp_path)
            control.write_status(RunStatus.FINISHED, step=i)
        runs = list_runs(tmp_path)
        assert [r["run_id"] for r in runs] == ["new", "old"]

    def test_a_run_with_no_status_is_still_listed(self, tmp_path: Path) -> None:
        """A crashed-at-startup run must not disappear from the orchestrator."""
        RunDirs.for_run("broken", tmp_path).ensure()
        runs = list_runs(tmp_path)
        assert runs[0]["run_id"] == "broken"
        assert runs[0]["status"] == "unknown"


class TestRunIds:
    def test_are_unique(self) -> None:
        assert len({new_run_id() for _ in range(100)}) == 100

    def test_sort_chronologically(self) -> None:
        """Time-prefixed, so `ls` in the runs directory is useful."""
        first = new_run_id()
        second = new_run_id()
        assert first.split("-")[0] <= second.split("-")[0]


class TestNullControl:
    def test_keeps_the_loop_branch_free(self) -> None:
        """An ejected script run bare needs no control file.

        A null object rather than `if control is not None` scattered through the
        training loop.
        """
        null = NullControl("x")
        assert null.poll() is None
        assert null.wait_while_paused()[0] is ControlCommand.RESUME
        null.write_status(RunStatus.RUNNING)
        null.send(ControlCommand.STOP)


class TestRunIdFromEnvironment:
    def test_picks_up_fresnel_run_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """How a launched script knows which run it is.

        The API mints the id, passes it in the environment, and the generated
        script's bare `ControlFile()` finds it -- which is why the same script
        works whether launched by the UI or run by hand.
        """
        monkeypatch.setenv("FRESNEL_RUN_ID", "from-env")
        monkeypatch.setenv("FRESNEL_HOME", str(tmp_path))
        control = ControlFile(home=tmp_path)
        assert control.run_id == "from-env"

    def test_mints_one_when_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FRESNEL_RUN_ID", raising=False)
        control = ControlFile(home=tmp_path)
        assert control.run_id

"""Multi-stage training: `Pipeline` + `TrainLoop(stage=...)`.

The contract (ARCHITECTURE.md section 14, amendment 11): stages share one run --
one control channel, one continuous step axis, one observer lifetime, one status
file -- while each keeps its own optimizer and schedule.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from fresnel.lib.models import nano_gpt  # noqa: E402
from fresnel.lib.rewards import exact_match  # noqa: E402
from fresnel.lib.tasks import arithmetic  # noqa: E402
from fresnel.lib.train import Pipeline, dpo, grpo, sft  # noqa: E402
from fresnel.runtime.control import ControlCommand, ControlFile  # noqa: E402
from fresnel.runtime.events import BaseObserver, RunContext, StepContext  # noqa: E402


class Lifecycle(BaseObserver):
    def __init__(self) -> None:
        self.steps: list[int] = []
        self.starts = 0
        self.ends = 0

    def on_run_start(self, ctx: RunContext) -> None:
        self.starts += 1

    def on_step(self, ctx: StepContext) -> None:
        self.steps.append(ctx.event.step)

    def on_run_end(self, ctx: RunContext) -> None:
        self.ends += 1


class StopAfter(BaseObserver):
    """Sends STOP through the control file once a given global step is reached."""

    def __init__(self, control: ControlFile, at: int) -> None:
        self.control = control
        self.at = at

    def on_step(self, ctx: StepContext) -> None:
        if ctx.event.step == self.at:
            self.control.send(ControlCommand.STOP)


def _setup(tmp_path: Path) -> tuple[Any, Any, ControlFile]:
    task = arithmetic(n_digits=1, block_size=16)
    model = nano_gpt(task, n_layer=1, n_head=2, d_model=32, block_size=16)
    return task, model, ControlFile(run_id="pipe", home=tmp_path)


def _run(
    tmp_path: Path,
    observers: list[Any],
    control: ControlFile,
    task: Any,
    model: Any,
    *,
    planned: bool = False,
) -> Pipeline:
    pipe = Pipeline(
        ["sft", "grpo", "dpo"], steps=[3, 3, 3] if planned else None, control=control
    )
    kw: dict[str, Any] = {
        "steps": 3,
        "eval_every": 0,
        "checkpoint_every": 2,
        "observers": observers,
    }
    a = sft(model, task, batch_size=8, stage=pipe.stage("sft"), **kw)
    a.start()
    b = grpo(
        a.model,
        task,
        reward=exact_match(),
        group_size=2,
        prompts_per_step=2,
        stage=pipe.stage("grpo"),
        **kw,
    )
    b.start()
    c = dpo(b.model, task, pairs_per_step=2, stage=pipe.stage("dpo"), **kw)
    c.start()
    return pipe


def test_stages_share_one_step_axis_and_observer_lifetime(tmp_path: Path) -> None:
    task, model, control = _setup(tmp_path)
    obs = Lifecycle()
    pipe = _run(tmp_path, [obs], control, task, model)

    assert obs.steps == list(range(1, 10))
    assert (obs.starts, obs.ends) == (1, 1)
    assert pipe.step == 9
    assert [(s["name"], s["start"], s["end"], s["status"]) for s in pipe.summary] == [
        ("sft", 1, 3, "done"),
        ("grpo", 4, 6, "done"),
        ("dpo", 7, 9, "done"),
    ]


def test_checkpoints_are_named_by_stage_and_global_step(tmp_path: Path) -> None:
    task, model, control = _setup(tmp_path)
    _run(tmp_path, [], control, task, model)
    names = sorted(p.name for p in control.dirs.checkpoints.glob("*.pt"))
    # checkpoint_every=2 counts each stage's own steps; labels use global steps.
    assert names == sorted(
        [
            "sft_step000002.pt",
            "sft_final.pt",
            "grpo_step000005.pt",
            "grpo_final.pt",
            "dpo_step000008.pt",
            "dpo_final.pt",
            "final.pt",
        ]
    )
    status = json.loads(control.dirs.status.read_text())
    assert status["status"] == "finished"
    assert status["step"] == 9 and status["stage"] == "dpo"
    assert [s["name"] for s in status["stages"]] == ["sft", "grpo", "dpo"]


def test_stop_in_one_stage_skips_the_rest(tmp_path: Path) -> None:
    task, model, control = _setup(tmp_path)
    obs = Lifecycle()
    pipe = _run(tmp_path, [obs, StopAfter(control, at=4)], control, task, model)

    assert pipe.stopped
    assert max(obs.steps) == 4  # stopped at the boundary before global step 5
    assert obs.ends == 1  # observers still finish exactly once
    assert [s["status"] for s in pipe.summary] == ["done", "stopped"]
    status = json.loads(control.dirs.status.read_text())
    assert status["status"] == "stopped"
    assert (control.dirs.checkpoints / "final.pt").is_file()


def test_pipeline_rejects_bad_stage_names() -> None:
    with pytest.raises(ValueError):
        Pipeline(["sft", "sft"])
    with pytest.raises(KeyError):
        Pipeline(["sft"]).stage("dpo")


def test_latest_trainer_ref_picks_that_stages_checkpoint(tmp_path: Path) -> None:
    """`run:latest-sft` on a pipeline run is the model as SFT left it."""
    from fresnel.runtime.control import resolve_run_ref

    task, model, control = _setup(tmp_path)
    _run(tmp_path, [], control, task, model)
    control.dirs.graph.write_text(
        '{"nodes": [{"type": "train.sft"}, {"type": "train.grpo"}]}'
    )

    assert resolve_run_ref("run:latest-sft", tmp_path).endswith(
        "pipe/checkpoints/sft_final.pt"
    )
    assert resolve_run_ref("run:latest", tmp_path).endswith("pipe/checkpoints/final.pt")
    assert resolve_run_ref("run:latest-sft/final", tmp_path).endswith(
        "checkpoints/final.pt"
    )


class StatusProbe(BaseObserver):
    """Reads status.json on each step; the trainer writes it after the step."""

    def __init__(self, control: ControlFile) -> None:
        self.control = control
        self.seen: list[dict[str, Any]] = []

    def on_step(self, ctx: StepContext) -> None:
        self.seen.append(json.loads(self.control.dirs.status.read_text()))


def test_planned_steps_give_whole_run_and_per_stage_counters(tmp_path: Path) -> None:
    """With step counts (the compiled case) the total is known from step 1."""
    task, model, control = _setup(tmp_path)
    probe = StatusProbe(control)
    _run(tmp_path, [probe], control, task, model, planned=True)

    # status.json lags the event by one step; look at the stage-two writes.
    in_grpo = [s for s in probe.seen if s.get("stage") == "grpo"]
    assert in_grpo and all(s["total_steps"] == 9 for s in probe.seen)
    assert {s["stage_steps"] for s in in_grpo} == {3}
    assert all(0 <= s["stage_step"] <= 3 for s in in_grpo)
    first = probe.seen[0]["stages"]
    assert [x["status"] for x in first] == ["running", "pending", "pending"]
    assert [(x["start"], x["end"]) for x in first] == [(1, 3), (4, 6), (7, 9)]

    final = json.loads(control.dirs.status.read_text())
    assert final["total_steps"] == 9 and final["step"] == 9
    assert [x["status"] for x in final["stages"]] == ["done", "done", "done"]


def test_planned_stages_after_a_stop_are_marked_skipped(tmp_path: Path) -> None:
    task, model, control = _setup(tmp_path)
    pipe = _run(
        tmp_path, [StopAfter(control, at=4)], control, task, model, planned=True
    )
    assert [s["status"] for s in pipe.summary] == ["done", "stopped", "skipped"]


def test_step_counts_must_match_stages() -> None:
    with pytest.raises(ValueError):
        Pipeline(["sft", "dpo"], steps=[1])

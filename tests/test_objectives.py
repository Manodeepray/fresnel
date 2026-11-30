"""Phase 4 trainers: SFT, DPO, GRPO/RLOO run on the shared loop, a few CPU steps each."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("duckdb")

from fresnel.lib.models import from_checkpoint, nano_gpt, resolve_checkpoint  # noqa: E402
from fresnel.lib.rewards import brevity, exact_match, format_ok  # noqa: E402
from fresnel.lib.tasks import arithmetic  # noqa: E402
from fresnel.lib.train import dpo, grpo, sft  # noqa: E402
from fresnel.runtime.control import ControlFile  # noqa: E402
from fresnel.runtime.events import BaseObserver, StepContext  # noqa: E402

FAST: dict[str, Any] = {
    "eval_every": 0,
    "checkpoint_every": 0,
    "warmup_steps": 1,
    "log_every": 100,
}


class Collect(BaseObserver):
    def __init__(self) -> None:
        super().__init__(every=1)
        self.events: list[Any] = []

    def on_step(self, ctx: StepContext) -> None:
        self.events.append(ctx.event)


@pytest.fixture
def task() -> Any:
    return arithmetic(n_digits=1, block_size=16)


def _model(task: Any) -> Any:
    return nano_gpt(task, n_layer=1, n_head=2, d_model=32, block_size=16)


class TestTask:
    def test_prompts_answers_and_pairs_are_consistent(self, task: Any) -> None:
        for prompt, answer in task.prompts(5):
            a, b = prompt[:-1].split("+")
            assert int(answer) == int(a) + int(b)
        for _prompt, chosen, rejected in task.pairs(5):
            assert chosen != rejected and chosen.endswith("\n")

    def test_preview_is_json_ready(self, task: Any) -> None:
        json.dumps(task.preview(4))


class TestRewards:
    def test_exact_match_and_format(self) -> None:
        assert exact_match()("1+2=", "3\n", "3") == 1.0
        assert exact_match()("1+2=", "4\n", "3") == 0.0
        assert format_ok()("1+2=", "3\n", "3") == 1.0
        assert format_ok()("1+2=", "x", "3") == 0.0

    def test_brevity_is_hackable_by_design(self) -> None:
        assert brevity()("1+2=", "", "3") == 1.0


class TestTrainers:
    def test_sft_runs_and_writes_dataset_preview(
        self, task: Any, tmp_path: Path
    ) -> None:
        c = Collect()
        loop = sft(
            _model(task),
            task,
            steps=3,
            batch_size=8,
            observers=[c],
            control=ControlFile(run_id="sft", home=tmp_path),
            **FAST,
        ).start()
        assert loop.step == 3 and len(c.events) == 3
        assert (loop.dirs.artifacts / "dataset.json").is_file()

    def test_dpo_logs_preference_metrics_and_samples(
        self, task: Any, tmp_path: Path
    ) -> None:
        c = Collect()
        loop = dpo(
            _model(task),
            task,
            steps=2,
            pairs_per_step=4,
            sample_every=1,
            observers=[c],
            control=ControlFile(run_id="dpo", home=tmp_path),
            **FAST,
        ).start()
        assert "rewards/margin" in c.events[-1].metrics
        assert list(loop.dirs.artifacts.glob("samples_*.json"))

    @pytest.mark.parametrize("advantage", ["group", "rloo"])
    def test_grpo_logs_each_reward_separately(
        self, task: Any, tmp_path: Path, advantage: str
    ) -> None:
        c = Collect()
        grpo(
            _model(task),
            task,
            exact_match(),
            format_ok(),
            steps=2,
            group_size=4,
            prompts_per_step=2,
            advantage=advantage,
            sample_every=1,
            observers=[c],
            control=ControlFile(run_id=f"grpo-{advantage}", home=tmp_path),
            **FAST,
        ).start()
        m = c.events[-1].metrics
        assert {"reward/mean", "reward/correct", "reward/format", "kl"} <= set(m)

    def test_checkpoint_round_trip_via_run_ref(self, task: Any, tmp_path: Path) -> None:
        model = _model(task)
        sft(
            model,
            task,
            steps=2,
            batch_size=4,
            control=ControlFile(run_id="rt", home=tmp_path),
            **FAST,
        ).start()
        path = resolve_checkpoint("run:rt", home=str(tmp_path))
        loaded = from_checkpoint(path)
        x = torch.tensor([[1, 2, 3]])
        model.eval()
        loaded.eval()
        assert torch.allclose(model(x)[0], loaded(x)[0], atol=1e-6)

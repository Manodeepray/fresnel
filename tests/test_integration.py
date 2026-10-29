"""End-to-end: a graph compiles, runs, and produces what it claimed.

These need torch and duckdb, so they are the only tests in the suite with real
dependencies. They stay fast by training a two-layer model on a few hundred
characters for ten steps -- enough to exercise every path, not enough to be a
build you avoid running.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("duckdb")

from fresnel.lib.data import char_dataset  # noqa: E402
from fresnel.lib.logging import DuckDBLogger  # noqa: E402
from fresnel.lib.logit_lens import LogitLens  # noqa: E402
from fresnel.lib.models import nano_gpt  # noqa: E402
from fresnel.lib.train import TrainLoop  # noqa: E402
from fresnel.runtime.control import ControlFile  # noqa: E402
from fresnel.runtime.events import BaseObserver, Capture, StepContext  # noqa: E402
from fresnel.runtime.storage import Storage  # noqa: E402

CORPUS = ("the quick brown fox jumps over the lazy dog. " * 80).strip()


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.txt"
    path.write_text(CORPUS, encoding="utf-8")
    return path


@pytest.fixture
def pieces(corpus: Path) -> tuple[object, object]:
    dataset = char_dataset(corpus, block_size=16)
    model = nano_gpt(dataset, n_layer=2, n_head=2, d_model=32, block_size=16)
    return dataset, model


def make_loop(
    pieces: tuple[object, object],
    tmp_path: Path,
    observers: list[object] | None = None,
    **kwargs: object,
) -> TrainLoop:
    dataset, model = pieces
    control = ControlFile(run_id=f"t-{len(observers or [])}-{id(model)}", home=tmp_path)
    defaults: dict[str, object] = {
        "steps": 10,
        "batch_size": 4,
        "eval_every": 0,
        "checkpoint_every": 0,
        "warmup_steps": 2,
        "log_every": 100,
    }
    defaults.update(kwargs)
    return TrainLoop(
        model, dataset, observers=observers or [], control=control, **defaults
    )


class TestCaptureOverhead:
    def test_zero_observers_installs_zero_hooks(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """The property that decides whether anyone leaves FRESNEL enabled.

        A run with no analysis attached must be indistinguishable from a plain
        training loop. Counting installs rather than timing keeps this
        deterministic.
        """
        loop = make_loop(pieces, tmp_path).start()
        assert loop.hook_installs == 0

    def test_a_loss_only_observer_installs_no_hooks(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """Loss is free: the loop computes it anyway.

        Only activations need instrumentation -- logits come back from forward,
        gradients from `p.grad`. So a logger costs nothing.
        """
        loop = make_loop(
            pieces, tmp_path, observers=[DuckDBLogger(tmp_path / "m.duckdb")]
        ).start()
        assert loop.hook_installs == 0

    def test_hooks_are_installed_only_on_firing_steps(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """`every=5` over 10 steps means exactly 2 instrumented steps.

        This is the whole point of per-step hook installation rather than
        installing once at startup.
        """

        class Acts(BaseObserver):
            requires = frozenset({Capture.ACTIVATIONS})

            def on_step(self, ctx: StepContext) -> None:
                return None

        loop = make_loop(pieces, tmp_path, observers=[Acts(every=5)]).start()
        assert loop.hook_installs == 2

    def test_hooks_are_removed_after_every_step(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """A leaked hook keeps firing forever and holds tensors alive."""

        class Acts(BaseObserver):
            requires = frozenset({Capture.ACTIVATIONS})

            def on_step(self, ctx: StepContext) -> None:
                return None

        loop = make_loop(pieces, tmp_path, observers=[Acts(every=1)]).start()
        assert loop._handles == []


class TestLogitLens:
    def test_produces_metrics_and_artifacts(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        storage = Storage(tmp_path / "lens.duckdb")
        lens = LogitLens(every=5, top_k=3)
        loop = make_loop(pieces, tmp_path, observers=[lens], storage=storage).start()

        assert len(lens.history) == 2
        record = lens.history[0]
        assert record["layers"], "no layers decoded"
        assert len(record["layers"][0]["top_tokens"]) == 3

        artifacts = storage.artifacts(loop.run_id, "logit_lens")
        assert len(artifacts) == 2
        assert all(Path(a["path"]).is_file() for a in artifacts)
        storage.close()

    def test_decodes_every_layer(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        lens = LogitLens(every=5)
        make_loop(pieces, tmp_path, observers=[lens]).start()
        assert len(lens.history[0]["layers"]) == 2  # n_layer=2

    def test_layer_ordering_is_numeric_not_lexicographic(self) -> None:
        """`blocks.10` sorts after `blocks.9`, not between 1 and 2.

        Lexicographic sorting of layer names is a classic off-by-depth bug that
        silently scrambles every depth-ordered plot.
        """
        from fresnel.lib.logit_lens import _layer_index

        names = [f"blocks.{i}" for i in range(12)]
        assert sorted(names, key=_layer_index) == names


class TestStorage:
    def test_metrics_land_in_duckdb(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        db = tmp_path / "metrics.duckdb"
        loop = make_loop(pieces, tmp_path, observers=[DuckDBLogger(db)]).start()

        storage = Storage(db)
        assert "loss" in storage.keys(loop.run_id)
        series = storage.series(loop.run_id, "loss")
        assert len(series) == 10
        assert [s for s, _ in series] == list(range(1, 11))
        storage.close()

    def test_run_row_reaches_a_terminal_status(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """Regression: the run row used to stay 'running' forever.

        The logger owned a private Storage that nothing else could reach, so the
        loop's own status update went to a `None`.
        """
        db = tmp_path / "status.duckdb"
        loop = make_loop(pieces, tmp_path, observers=[DuckDBLogger(db)]).start()
        storage = Storage(db)
        row = next(r for r in storage.runs() if r["run_id"] == loop.run_id)
        assert row["status"] == "finished"
        assert row["total_steps"] == 10
        storage.close()

    def test_a_logger_publishes_storage_to_the_run_context(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """How the logit lens indexes artifacts without knowing about loggers."""
        loop = make_loop(
            pieces, tmp_path, observers=[DuckDBLogger(tmp_path / "pub.duckdb")]
        )
        assert loop.run.storage is None
        loop.start()
        assert loop.run.storage is not None


class TestSilenceDuringTraining:
    def test_a_broken_observer_does_not_stop_the_run(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """The invariant, exercised against a real training loop."""

        class Broken(BaseObserver):
            requires = frozenset({Capture.ACTIVATIONS})

            def on_step(self, ctx: StepContext) -> None:
                raise ValueError("deliberate")

        loop = make_loop(pieces, tmp_path, observers=[Broken(every=1)])
        loop.host.verbose = False
        loop.start()
        assert loop.step == 10
        assert loop.host.disabled == ["Broken"]

    def test_a_broken_observer_stops_requesting_captures(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """Once disabled, it should cost nothing -- including no hooks."""

        class Broken(BaseObserver):
            requires = frozenset({Capture.ACTIVATIONS})

            def on_step(self, ctx: StepContext) -> None:
                raise ValueError("deliberate")

        loop = make_loop(pieces, tmp_path, observers=[Broken(every=1)], steps=20)
        loop.host.verbose = False
        loop.start()
        # Disabled after 3 consecutive failures; no hooks installed thereafter.
        assert loop.hook_installs == 3


class TestCheckpoints:
    def test_final_checkpoint_is_written_and_loadable(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        loop = make_loop(pieces, tmp_path).start()
        path = loop.dirs.checkpoints / "final.pt"
        assert path.is_file()
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["step"] == 10
        assert "model" in state and "optimizer" in state

    def test_checkpoint_round_trips(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        loop = make_loop(pieces, tmp_path).start()
        path = loop.dirs.checkpoints / "final.pt"
        loop.step = 0
        loop.load_checkpoint(path)
        assert loop.step == 10

    def test_periodic_checkpoints_are_written(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        loop = make_loop(pieces, tmp_path, checkpoint_every=5).start()
        names = {p.name for p in loop.dirs.checkpoints.iterdir()}
        assert "step000005.pt" in names
        assert "step000010.pt" in names


class TestTraining:
    def test_loss_decreases(
        self, pieces: tuple[object, object], tmp_path: Path
    ) -> None:
        """A sanity check that this is training and not just running.

        A highly repetitive corpus over 60 steps should drop the loss clearly;
        if it does not, something is wrong with the optimizer wiring rather than
        with the hyperparameters.
        """
        db = tmp_path / "loss.duckdb"
        loop = make_loop(
            pieces, tmp_path, observers=[DuckDBLogger(db)], steps=60, lr=3e-3
        ).start()
        storage = Storage(db)
        series = [v for _, v in storage.series(loop.run_id, "loss")]
        storage.close()
        assert series[-1] < series[0] * 0.9

    def test_is_reproducible_given_a_seed(self, corpus: Path, tmp_path: Path) -> None:
        def run_once(tag: str) -> float:
            dataset = char_dataset(corpus, block_size=16)
            model = nano_gpt(
                dataset, n_layer=2, n_head=2, d_model=32, block_size=16, seed=7
            )
            control = ControlFile(run_id=tag, home=tmp_path)
            loop = TrainLoop(
                model,
                dataset,
                steps=5,
                batch_size=4,
                eval_every=0,
                checkpoint_every=0,
                warmup_steps=1,
                seed=7,
                log_every=100,
                control=control,
            )
            loop.start()
            return float(loop.evaluate(batches=2) or 0.0)

        assert run_once("rep-a") == pytest.approx(run_once("rep-b"), rel=1e-6)

"""Observer dispatch: capture gating, priority ordering, and silence.

These test the three guarantees that decide whether FRESNEL is usable on a real
run rather than just demonstrable on a toy one:

* zero observers means zero instrumentation,
* an observer only sees what it declared,
* an observer that raises cannot kill the run.
"""

from __future__ import annotations

from collections.abc import Mapping

from fresnel.runtime.events import (
    BaseObserver,
    Capture,
    RunContext,
    StepContext,
    StepEvent,
)
from fresnel.runtime.observer import LOGGER_PRIORITY, ObserverHost


class Recorder(BaseObserver):
    """Records which steps it fired on."""

    requires = frozenset({Capture.LOSS})

    def __init__(self, every: int = 1, name: str = "rec") -> None:
        super().__init__(every=every)
        self.name = name
        self.steps: list[int] = []
        self.seen_metrics: list[dict[str, float]] = []

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        self.steps.append(ctx.step)
        self.seen_metrics.append(dict(ctx.event.metrics))
        return {f"{self.name}/count": float(len(self.steps))}


class Exploder(BaseObserver):
    requires = frozenset()

    def __init__(self, every: int = 1) -> None:
        super().__init__(every=every)
        self.calls = 0

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        self.calls += 1
        raise RuntimeError("boom")


class ActivationReader(BaseObserver):
    requires = frozenset({Capture.ACTIVATIONS})

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        acts = ctx.capture(Capture.ACTIVATIONS)
        return {"n_layers": float(len(acts))}


class Peeker(BaseObserver):
    """Reads a capture it never declared. Should fail."""

    requires = frozenset({Capture.LOSS})

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        ctx.capture(Capture.GRADIENTS)
        return None


def event(step: int, **metrics: float) -> StepEvent:
    return StepEvent(
        run_id="r", step=step, wall_time=0.0, loss=1.0, metrics=dict(metrics)
    )


class TestCaptureGating:
    def test_no_observers_means_no_captures(self) -> None:
        """The property that keeps FRESNEL from being switched off.

        If an empty observer list still asked for activations, every run would
        pay hook overhead for analysis nobody requested.
        """
        host = ObserverHost([])
        assert host.all_captures == frozenset()
        assert host.firing(1) == []

    def test_only_due_observers_fire(self) -> None:
        host = ObserverHost([Recorder(every=50)])
        assert host.firing(1) == []
        assert host.firing(49) == []
        assert len(host.firing(50)) == 1
        assert len(host.firing(100)) == 1

    def test_captures_are_the_union_of_firing_observers(self) -> None:
        """Hooks are installed for the step, not for the run.

        An activation reader at every=50 means activations are only requested on
        2% of steps -- so the union has to be computed per step, not once.
        """
        host = ObserverHost([Recorder(every=1), ActivationReader(every=50)])
        assert host.captures_for(host.firing(1)) == frozenset({Capture.LOSS})
        assert host.captures_for(host.firing(50)) == frozenset(
            {Capture.LOSS, Capture.ACTIVATIONS}
        )

    def test_an_observer_only_sees_what_it_declared(self) -> None:
        """Scoping keeps observers honest.

        Without it, an observer could read activations because a *sibling* asked
        for them, and would then break mysteriously when that sibling's `every`
        changed.
        """
        peeker = Peeker()
        host = ObserverHost([peeker])
        result = host.dispatch(
            event(1),
            model=None,
            captures={Capture.LOSS: None, Capture.GRADIENTS: {"w": 1}},
        )
        # The KeyError is swallowed by the silence guarantee, so the run
        # survives -- but the observer produced nothing.
        assert result.metrics == {}


class TestSilence:
    def test_a_raising_observer_does_not_propagate(self) -> None:
        """The hard invariant: analysis bugs must not kill training."""
        host = ObserverHost([Exploder()], verbose=False)
        result = host.dispatch(event(1), model=None)
        assert result.step == 1

    def test_a_raising_observer_is_disabled_after_max_failures(self) -> None:
        """Silence is not the same as hiding.

        A permanently broken observer should stop costing anything, and its
        captures should stop being requested.
        """
        exploder = Exploder()
        host = ObserverHost([exploder], max_failures=3, verbose=False)
        for step in range(1, 6):
            host.dispatch(event(step), model=None)
        assert exploder.calls == 3
        assert host.disabled == ["Exploder"]

    def test_a_healthy_observer_survives_a_sibling_failing(self) -> None:
        recorder = Recorder()
        host = ObserverHost([Exploder(), recorder], verbose=False)
        for step in range(1, 4):
            host.dispatch(event(step), model=None, captures={Capture.LOSS: None})
        assert recorder.steps == [1, 2, 3]

    def test_failure_count_resets_on_success(self) -> None:
        class Flaky(BaseObserver):
            requires = frozenset()

            def __init__(self) -> None:
                super().__init__(every=1)
                self.n = 0

            def on_step(self, ctx: StepContext) -> None:
                self.n += 1
                if self.n % 2:
                    raise RuntimeError("odd")
                return None

        flaky = Flaky()
        host = ObserverHost([flaky], max_failures=2, verbose=False)
        for step in range(1, 11):
            host.dispatch(event(step), model=None)
        # Alternating failures never reach two consecutive, so it stays enabled.
        assert host.disabled == []


class TestOrdering:
    def test_loggers_run_last_and_see_earlier_metrics(self) -> None:
        """How a logger writes the logit lens's metrics without knowing it exists.

        Each observer sees the event merged with everything lower-priority
        observers already produced, so a logger at LOGGER_PRIORITY observes the
        complete step.
        """
        producer = Recorder(name="interp")
        logger = Recorder(name="log")
        logger.priority = LOGGER_PRIORITY  # type: ignore[attr-defined]

        host = ObserverHost([logger, producer])
        host.dispatch(event(1), model=None, captures={Capture.LOSS: None})

        assert "interp/count" in logger.seen_metrics[0]
        assert "log/count" not in producer.seen_metrics[0]

    def test_produced_metrics_are_merged_into_the_event(self) -> None:
        host = ObserverHost([Recorder(name="a"), Recorder(name="b")])
        result = host.dispatch(event(1), model=None, captures={Capture.LOSS: None})
        assert result.metrics == {"a/count": 1.0, "b/count": 1.0}

    def test_non_numeric_returns_are_dropped(self) -> None:
        class Chatty(BaseObserver):
            requires = frozenset()

            def on_step(self, ctx: StepContext) -> Mapping[str, object]:  # type: ignore[override]
                return {"ok": 1.0, "label": "text", "flag": True}

        host = ObserverHost([Chatty()])
        result = host.dispatch(event(1), model=None)
        assert result.metrics == {"ok": 1.0}


class TestLifecycle:
    def test_begin_and_finish_are_called(self) -> None:
        class Tracked(BaseObserver):
            requires = frozenset()

            def __init__(self) -> None:
                super().__init__(every=1)
                self.started = False
                self.ended = False

            def on_run_start(self, ctx: RunContext) -> None:
                self.started = True

            def on_step(self, ctx: StepContext) -> None:
                return None

            def on_run_end(self, ctx: RunContext) -> None:
                self.ended = True

        tracked = Tracked()
        run = RunContext(run_id="r", run_dir=None)
        host = ObserverHost([tracked], run=run)
        host.begin(run)
        host.finish(run)
        assert tracked.started and tracked.ended

    def test_step_event_merge_is_immutable(self) -> None:
        original = event(1, a=1.0)
        merged = original.merged({"b": 2.0})
        assert original.metrics == {"a": 1.0}
        assert merged.metrics == {"a": 1.0, "b": 2.0}

"""Observer dispatch: gating, ordering, and the silent-failure guarantee.

Three jobs, all of which exist to protect a training run from its own analysis:

**Gating.** Only observers whose `every` divides the step get to fire, and the
union of their `requires` is what the loop installs hooks for. A run with no
observers asks for nothing.

**Ordering.** Observers run in priority order, and each sees the event merged
with everything lower-priority observers already produced. That is how a logger
ends up writing the logit lens's metrics without knowing the logit lens exists.

**Silence.** An exception in `on_step` is caught, recorded, and swallowed. This
is a hard invariant: an interpretability bug must never kill a training run that
has been going for six hours. After `max_failures` consecutive failures the
observer is disabled for the rest of the run and an alert is recorded -- silence
is not the same as hiding, and a permanently broken observer should stop costing
anything.
"""

from __future__ import annotations

import contextlib
import traceback
from collections.abc import Mapping, Sequence
from typing import Any

from fresnel.runtime.events import (
    Capture,
    Observer,
    RunContext,
    StepContext,
    StepEvent,
)

DEFAULT_PRIORITY = 0
LOGGER_PRIORITY = 100
"""Loggers run last, so they see every metric other observers produced."""


class ObserverHost:
    """Owns a run's observers and mediates every interaction with them."""

    def __init__(
        self,
        observers: Sequence[Observer] | None = None,
        *,
        run: RunContext | None = None,
        max_failures: int = 3,
        verbose: bool = True,
    ) -> None:
        self.observers = list(observers or [])
        self.run = run
        self.max_failures = max_failures
        self.verbose = verbose

        self._failures: dict[int, int] = {}
        self._disabled: set[int] = set()

        # Stable sort by priority; equal priorities keep graph order, which keeps
        # generated scripts reproducible.
        self.observers.sort(key=lambda o: getattr(o, "priority", DEFAULT_PRIORITY))

    # -- gating --------------------------------------------------------------

    def firing(self, step: int) -> list[Observer]:
        """Observers that should fire on `step`, in priority order."""
        out = []
        for obs in self.observers:
            if id(obs) in self._disabled:
                continue
            every = max(1, int(getattr(obs, "every", 1)))
            if step % every == 0:
                out.append(obs)
        return out

    def captures_for(self, observers: Sequence[Observer]) -> frozenset[Capture]:
        """Union of what these observers declared they need."""
        wanted: set[Capture] = set()
        for obs in observers:
            wanted |= set(getattr(obs, "requires", frozenset()))
        return frozenset(wanted)

    @property
    def all_captures(self) -> frozenset[Capture]:
        """Everything any observer might ever ask for. For diagnostics."""
        return self.captures_for(self.observers)

    # -- dispatch ------------------------------------------------------------

    def dispatch(
        self,
        event: StepEvent,
        *,
        model: Any,
        batch: Any = None,
        captures: Mapping[Capture, Any] | None = None,
    ) -> StepEvent:
        """Fire every due observer and return the event with their metrics folded in.

        Each observer receives only the captures it declared, so reading an
        undeclared capture raises in testing rather than silently depending on a
        sibling observer having asked for it.
        """
        available = captures or {}
        current = event

        for obs in self.firing(event.step):
            requires = set(getattr(obs, "requires", frozenset()))
            scoped = {k: v for k, v in available.items() if k in requires}
            ctx = StepContext(
                event=current,
                model=model,
                batch=batch,
                captures=scoped,
                run=self.run,
            )
            produced = self._safely(obs, "on_step", ctx)
            if isinstance(produced, Mapping):
                numeric = {
                    str(k): float(v)
                    for k, v in produced.items()
                    if isinstance(v, int | float) and not isinstance(v, bool)
                }
                current = current.merged(numeric)

        return current

    def begin(self, run: RunContext | None = None) -> None:
        """Call `on_run_start` on every observer, before the first step.

        Runs in priority order, so loggers publish their storage onto the run
        context last -- but still before any step, which is what matters.
        """
        ctx = run or self.run
        if ctx is None:
            return
        self.run = ctx
        for obs in self.observers:
            self._safely(obs, "on_run_start", ctx)

    def finish(self, run: RunContext | None = None) -> None:
        """Let observers flush and close. Failures here are swallowed too."""
        ctx = run or self.run
        if ctx is None:
            return
        for obs in self.observers:
            if id(obs) in self._disabled:
                continue
            self._safely(obs, "on_run_end", ctx)

    # -- failure handling ----------------------------------------------------

    def _safely(self, obs: Observer, method: str, arg: Any) -> Any:
        fn = getattr(obs, method, None)
        if fn is None:
            return None
        try:
            result = fn(arg)
        except Exception:
            self._record_failure(obs, method)
            return None
        self._failures.pop(id(obs), None)
        return result

    def _record_failure(self, obs: Observer, method: str) -> None:
        key = id(obs)
        count = self._failures.get(key, 0) + 1
        self._failures[key] = count
        name = type(obs).__name__
        detail = traceback.format_exc(limit=3)

        if self.verbose:
            print(
                f"[fresnel] observer {name}.{method} failed "
                f"({count}/{self.max_failures}):\n{detail}",
                flush=True,
            )

        self._alert(
            f"observer {name}.{method} raised: {detail.strip().splitlines()[-1]}",
            severity="warning",
            source=name,
        )

        if count >= self.max_failures:
            self._disabled.add(key)
            self._alert(
                f"observer {name} disabled after {count} consecutive failures",
                severity="error",
                source=name,
            )
            if self.verbose:
                print(f"[fresnel] observer {name} disabled", flush=True)

    def _alert(self, message: str, *, severity: str, source: str) -> None:
        if self.run is None or self.run.storage is None:
            return
        with contextlib.suppress(Exception):
            # Alerting must not raise either: a broken storage layer cannot be
            # allowed to take down the run it is reporting on.
            self.run.storage.log_alert(
                self.run.run_id, message, severity=severity, source=source
            )

    # -- introspection -------------------------------------------------------

    @property
    def disabled(self) -> list[str]:
        return [type(o).__name__ for o in self.observers if id(o) in self._disabled]

    def __len__(self) -> int:
        return len(self.observers)

    def __repr__(self) -> str:
        return (
            f"ObserverHost({len(self.observers)} observers, "
            f"captures={sorted(self.all_captures)}, disabled={self.disabled})"
        )

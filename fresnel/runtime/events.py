"""Step events, capture declarations, and the observer protocol.

This module sits below both `fresnel.nodes` and `fresnel.lib`, so the training
loop and the node declarations can share these types without either importing
the other. It has no third-party dependencies -- `nn.Module` and friends are
referenced only under `TYPE_CHECKING`, so `import fresnel` never pulls in torch.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from fresnel.runtime.storage import Storage


class Capture(StrEnum):
    """What an observer needs the training loop to make available.

    This is the single most load-bearing performance decision in FRESNEL. An
    observer declares its demand; the loop installs **only** the hooks some
    active observer asked for, and **only** on steps where that observer
    actually fires.

    Two properties this must preserve:

    * A run with no observers has zero hook overhead.
    * An observer with `every=50` means its hooks are live on 2% of steps.

    Get this wrong and FRESNEL becomes a tool people switch off before real
    runs, which defeats the entire premise of continuous interpretability.
    """

    LOSS = "loss"
    """Always available; costs nothing. The loop computes it regardless."""

    LOGITS = "logits"
    """Model output logits for the current batch."""

    ACTIVATIONS = "activations"
    """Per-layer residual stream / block outputs. Needs forward hooks."""

    GRADIENTS = "gradients"
    """Per-parameter gradients. Read after backward, before the optimizer step."""

    WEIGHTS = "weights"
    """Live parameter tensors."""

    OPTIMIZER = "optimizer_state"
    """Optimizer state dict -- momentum buffers and friends."""


FREE_CAPTURES: frozenset[Capture] = frozenset({Capture.LOSS})
"""Captures that require no hooks and so never gate anything."""

HOOK_CAPTURES: frozenset[Capture] = frozenset({Capture.ACTIVATIONS})
"""Captures that require installing forward hooks for the step.

Only activations need hooks. Logits come back from the forward call, gradients
are readable from `p.grad` after backward, and weights and optimizer state are
simply there -- so those are gated by `every` but cost no instrumentation. This
set is what the loop checks to decide whether to install anything at all.
"""


@dataclass(frozen=True, slots=True)
class StepEvent:
    """One training step's scalar record.

    Deliberately scalars only. Heavy artifacts -- a logit-lens grid, an
    attention matrix -- are written to storage by the observer that produced
    them and referenced by `(run_id, step)`. Putting tensors in the event would
    make the stream unserializable and the WebSocket payload enormous.
    """

    run_id: str
    step: int
    wall_time: float
    loss: float | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)

    def merged(self, extra: Mapping[str, float]) -> StepEvent:
        """Return a copy with `extra` folded into `metrics`."""
        if not extra:
            return self
        return StepEvent(
            run_id=self.run_id,
            step=self.step,
            wall_time=self.wall_time,
            loss=self.loss,
            metrics={**self.metrics, **extra},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "step": self.step,
            "wall_time": self.wall_time,
            "loss": self.loss,
            "metrics": dict(self.metrics),
        }


@dataclass(slots=True)
class RunContext:
    """Run-scoped information handed to observers at start and end."""

    run_id: str
    run_dir: Any
    storage: Storage | None = None
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StepContext:
    """What an observer sees when it fires.

    `captures` contains exactly what the observer declared in `requires` -- and
    nothing else, even if another observer on the same step asked for more. That
    keeps an observer honest: if it reads something it did not declare, it gets a
    `KeyError` in testing rather than a silent dependency on a sibling.
    """

    event: StepEvent
    model: Any
    batch: Any = None
    captures: Mapping[Capture, Any] = field(default_factory=dict)
    run: RunContext | None = None

    @property
    def step(self) -> int:
        return self.event.step

    def capture(self, kind: Capture) -> Any:
        if kind not in self.captures:
            raise KeyError(f"observer read {kind!r} without declaring it in `requires`")
        return self.captures[kind]


@runtime_checkable
class Observer(Protocol):
    """Anything that can subscribe to a training run's step stream.

    A `Protocol` rather than a base class: `fresnel.lib` observers should be
    usable standalone, and structural typing means a user's own class needs no
    FRESNEL import to qualify. `runtime_checkable` so the loop can `isinstance`
    whatever it was handed.
    """

    every: int
    requires: frozenset[Capture]

    def on_run_start(self, ctx: RunContext) -> None: ...

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None: ...

    def on_run_end(self, ctx: RunContext) -> None: ...


class BaseObserver:
    """Convenience base for observers. Implementing `Observer` directly is fine.

    Subclasses set `requires` as a class attribute and override `on_step`.
    """

    requires: frozenset[Capture] = frozenset()

    def __init__(self, every: int = 1) -> None:
        if every < 1:
            raise ValueError("`every` must be >= 1")
        self.every = every

    def should_fire(self, step: int) -> bool:
        return step % self.every == 0

    def on_run_start(self, ctx: RunContext) -> None:
        """Called once before the first step, for every observer.

        This is also where shared infrastructure gets published: a logger owning
        a `Storage` assigns it to `ctx.storage` here, which is how an interp
        observer indexes its artifacts and how the host records alerts without
        either knowing a logger exists.
        """
        return None

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        raise NotImplementedError

    def on_run_end(self, ctx: RunContext) -> None:
        return None


def now() -> float:
    """Monotonic-ish wall time for step records."""
    return time.time()

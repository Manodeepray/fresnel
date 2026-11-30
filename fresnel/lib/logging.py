"""Logging observers.

Loggers use exactly the same observer protocol as interp tools, with no
privileged path through the runtime. If logging needed a special case, the
observer contract would be too weak to carry real analysis -- so keeping them
ordinary is a test of the contract, not just tidiness.

They run at `LOGGER_PRIORITY`, which is what makes a logger see metrics produced
by the logit lens on the same step without either knowing the other exists.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fresnel.runtime.events import BaseObserver, Capture, RunContext, StepContext
from fresnel.runtime.observer import LOGGER_PRIORITY
from fresnel.runtime.storage import Storage


class DuckDBLogger(BaseObserver):
    """Persist step metrics to a local DuckDB file."""

    requires = frozenset({Capture.LOSS})
    priority = LOGGER_PRIORITY

    def __init__(
        self,
        db: str | Path = "runs.duckdb",
        every: int = 1,
        flush_every: int = 50,
    ) -> None:
        super().__init__(every=every)
        self.storage = Storage(db, buffer=flush_every)
        self._run: RunContext | None = None

    def on_run_start(self, ctx: RunContext) -> None:
        """Publish this logger's storage to the run, and record the run row.

        Storage is shared infrastructure rather than this observer's private
        property: the logit lens indexes its `.npy` artifacts through
        `ctx.storage`, and the observer host records alerts there. Assigning it
        here is what connects them without any of them importing each other.
        """
        self._run = ctx
        if ctx.storage is None:
            ctx.storage = self.storage
        self.storage.record_run(
            ctx.run_id,
            config=ctx.config,
            status="running",
            total_steps=int(ctx.config.get("steps") or 0) or None,
        )

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        self.storage.log_event(ctx.event)
        return None

    def on_run_end(self, ctx: RunContext) -> None:
        """Flush, but do not close.

        The storage was published to the run context, so other observers and the
        training loop may still hold it. Closing a resource other code borrowed
        is how you get "database is closed" on the last line of a six-hour run.
        The loop closes it, because the loop is what knows the run is over.
        """
        self.storage.flush()


class WandBLogger(BaseObserver):
    """Mirror step metrics to Weights & Biases.

    FRESNEL does not try to replace W&B. Scalars go there, where people already
    have dashboards and alerting; the heavy interp artifacts stay local, because
    uploading a per-step tensor grid to a hosted service is neither cheap nor
    useful.

    `wandb` is an optional dependency, so a missing install degrades to a no-op
    rather than breaking a run -- consistent with the silent-failure invariant.
    """

    requires = frozenset({Capture.LOSS})
    priority = LOGGER_PRIORITY

    def __init__(
        self,
        project: str = "fresnel",
        run_name: str | None = None,
        entity: str | None = None,
        every: int = 1,
        mode: str = "online",
    ) -> None:
        super().__init__(every=every)
        self.project = project
        self.run_name = run_name
        self.entity = entity
        self.mode = mode
        self._wandb: Any = None
        self._started = False

    def _start(self, ctx: StepContext) -> None:
        self._started = True
        if self.mode == "disabled":
            return
        try:
            import wandb
        except ImportError:
            print(
                "[fresnel] wandb is not installed; W&B logging disabled. "
                "Install with: pip install 'fresnel[wandb]'",
                flush=True,
            )
            return

        run_id = ctx.run.run_id if ctx.run else None
        self._wandb = wandb
        wandb.init(
            project=self.project,
            entity=self.entity,
            name=self.run_name or run_id,
            mode=self.mode,
            config=dict(ctx.run.config) if ctx.run else {},
            reinit=True,
        )

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        if not self._started:
            self._start(ctx)
        if self._wandb is None:
            return None

        payload: dict[str, float] = dict(ctx.event.metrics)
        if ctx.event.loss is not None:
            payload["loss"] = ctx.event.loss
        self._wandb.log(payload, step=ctx.event.step)
        return None

    def on_run_end(self, ctx: RunContext) -> None:
        if self._wandb is not None:
            self._wandb.finish()

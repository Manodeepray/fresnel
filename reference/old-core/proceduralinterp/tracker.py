"""
ProceduralInterp — main tracker.

Minimal integration (3-5 lines):

    from proceduralinterp import tracker as pit

    tracker = pit.Tracker(model, run_id="run_001")
    tracker.attach()

    # inside training loop:
    tracker.step(loss=loss.item())

    tracker.detach()

See system-design/00-overview.md and system-design/08-unified-interface.md.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .modules.base import InterpModule
from .models.metrics import StepSummary
from .models.experiment import Run, RunConfig, RunState, Experiment
from .storage.logger import MetricLogger

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

log = logging.getLogger(__name__)


class Tracker:
    """
    Attaches to a nn.Module and orchestrates all InterpModules each step.

    Core invariants:
    - Hook failures are silent — a broken module never crashes training.
    - Every intervention checkpoint is saved before the intervention executes
      (enforced in the intervention system, referenced here for context).
    - Logging is fire-and-forget; I/O failures are swallowed.

    Args:
        model:          The nn.Module being trained.
        run_id:         Unique run identifier. Auto-generated if omitted.
        experiment_id:  Parent experiment. Auto-generated if omitted.
        modules:        InterpModules to register. More can be added later.
        db_path:        DuckDB path for metric persistence.
        redis_url:      Redis URL for live streaming. None disables streaming.
        silent_hooks:   If True (default), module exceptions are caught and logged.
        log_every:      Minimum step interval between metric writes (default 1).
        layer_filter:   Callable(name) → bool. Only hook layers that return True.
    """

    def __init__(
        self,
        model: "nn.Module",
        run_id: str | None = None,
        experiment_id: str | None = None,
        modules: list[InterpModule] | None = None,
        db_path: str | Path = "proceduralinterp_metrics.duckdb",
        redis_url: str | None = None,
        silent_hooks: bool = True,
        log_every: int = 1,
        layer_filter: Any = None,
    ) -> None:
        self.model = model
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
        self.experiment_id = experiment_id or f"exp_{uuid.uuid4().hex[:8]}"
        self.silent_hooks = silent_hooks
        self.log_every = log_every
        self.layer_filter = layer_filter or (lambda _: True)

        self._modules: dict[str, InterpModule] = {}
        self._hooks: list[Any] = []           # torch RemovableHook handles
        self._step: int = 0
        self._attached: bool = False

        self._logger = MetricLogger(db_path=db_path, redis_url=redis_url)

        # Minimal run record (no PostgreSQL dep at this layer)
        self._run = Run(
            run_id=self.run_id,
            experiment_id=self.experiment_id,
            state=RunState.IDLE,
            config=RunConfig(script="", gpus=[]),
        )

        for m in (modules or []):
            self.register(m)

    # ------------------------------------------------------------------
    # Module registry
    # ------------------------------------------------------------------

    def register(self, module: InterpModule) -> "Tracker":
        """Add an InterpModule. Can be called before or after attach()."""
        self._modules[module.name] = module
        return self

    def unregister(self, name: str) -> "Tracker":
        self._modules.pop(name, None)
        return self

    # ------------------------------------------------------------------
    # Hook attachment
    # ------------------------------------------------------------------

    def attach(self) -> "Tracker":
        """Register PyTorch forward + backward hooks on the model."""
        if self._attached:
            return self

        for layer_name, layer in self.model.named_modules():
            if not layer_name or not self.layer_filter(layer_name):
                continue

            # Forward hook — captures layer output
            def make_fwd(name: str):
                def hook(_, __, output):
                    self._on_forward(name, output)
                return hook

            # Backward hook — captures layer gradient
            def make_bwd(name: str):
                def hook(_, __, grad_output):
                    if grad_output and grad_output[0] is not None:
                        self._on_backward(name, grad_output[0])
                return hook

            self._hooks.append(layer.register_forward_hook(make_fwd(layer_name)))
            self._hooks.append(layer.register_full_backward_hook(make_bwd(layer_name)))

        self._attached = True
        self._run.transition(RunState.RUNNING)
        log.info("Tracker attached to %s with %d modules", self.run_id, len(self._modules))
        return self

    def detach(self) -> "Tracker":
        """Remove all hooks. Safe to call multiple times."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._attached = False
        self._logger.close()
        self._run.transition(RunState.ENDED)
        return self

    # ------------------------------------------------------------------
    # Training loop interface
    # ------------------------------------------------------------------

    def step(self, loss: float | None = None, **kwargs) -> StepSummary | None:
        """
        Call once per optimizer step, after loss.backward() and optimizer.step().

        Returns the StepSummary (metrics + alerts) or None if skipped.
        """
        self._step += 1

        if self._step % self.log_every != 0:
            return None

        # Notify all modules: step begin
        for m in self._modules.values():
            self._safe_call(m.on_step_begin, self._step)

        # Collect outputs from all modules
        outputs: dict[str, dict[str, Any]] = {}
        for name, m in self._modules.items():
            result = self._safe_call(m.on_step_end, self._step, loss, **kwargs)
            if result:
                outputs[name] = result

        summary = StepSummary.from_module_outputs(
            run_id=self.run_id,
            step=self._step,
            loss=loss,
            module_outputs=outputs,
        )

        self._run.current_step = self._step
        self._run.loss = loss

        self._logger.log(summary)

        if summary.alerts:
            for alert in summary.alerts:
                log.warning("[%s] %s — %s", alert.severity.value, alert.module, alert.message)

        return summary

    # ------------------------------------------------------------------
    # Internal dispatch helpers
    # ------------------------------------------------------------------

    def _on_forward(self, layer_name: str, output: "torch.Tensor") -> None:
        for m in self._modules.values():
            self._safe_call(m.on_forward, layer_name, output, self._step)

    def _on_backward(self, layer_name: str, grad: "torch.Tensor") -> None:
        for m in self._modules.values():
            self._safe_call(m.on_backward, layer_name, grad, self._step)

    def _safe_call(self, fn, *args, **kwargs) -> Any:
        if not self.silent_hooks:
            return fn(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            log.debug("Module hook %s failed: %s", fn, e)
            return None

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "Tracker":
        return self.attach()

    def __exit__(self, *_) -> None:
        self.detach()

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def current_step(self) -> int:
        return self._step

    @property
    def state(self) -> RunState:
        return self._run.state

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "step": self._step,
            "state": self._run.state.value,
            "modules": list(self._modules.keys()),
            "attached": self._attached,
        }

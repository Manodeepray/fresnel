"""
Base class / Protocol for all interpretability modules.

Every module (EntropyTracker, LogitLensDecoder, LLMJudge, etc.) implements
this interface so the InterpretabilityTracker can dispatch uniformly.

See system-design/08-unified-interface.md §Module Protocol.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class InterpModule(ABC):
    """
    Abstract base for all analysis modules.

    Lifecycle hooks called by InterpretabilityTracker:
        on_step_begin  → before forward pass
        on_forward     → after each hooked layer's forward
        on_backward    → after each hooked layer's backward
        on_step_end    → after optimizer.step(); main compute site
        on_checkpoint  → when a checkpoint is being saved
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique module identifier (used for logging keys and event routing)."""
        ...

    def on_step_begin(self, step: int) -> None:
        """Called before the training forward pass."""

    def on_forward(self, layer_name: str, output: "torch.Tensor", step: int) -> None:
        """Called after a hooked layer's forward pass captures its output."""

    def on_backward(self, layer_name: str, grad: "torch.Tensor", step: int) -> None:
        """Called after a hooked layer's backward pass captures its gradient."""

    @abstractmethod
    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        """
        Main compute site. Called once per optimizer step.
        Must return a dict of metric_name → value for logging.
        Must NOT raise — wrap all logic in try/except if silent_hooks=True.
        """
        ...

    def on_checkpoint(self, step: int, checkpoint_path: str) -> None:
        """Called when a model checkpoint is saved. Use for SAE snapshots, etc."""

    def get_config(self) -> dict[str, Any]:
        """Return config dict for reproducibility logging."""
        return {}

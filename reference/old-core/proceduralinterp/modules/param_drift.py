"""
ParameterDriftTracker — measures how much each layer's weights change across training.

drift(layer, t0, t1) = ||W(t1) - W(t0)||_F / ||W(t0)||_F

See system-design/01-training-dynamics.md §1.5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from .base import InterpModule

if TYPE_CHECKING:
    import torch


@dataclass
class ParameterDriftTracker(InterpModule):
    """
    Args:
        checkpoint_interval: compute drift every N steps
        layers:              "all" or list of param name substrings
    """

    checkpoint_interval: int = 1000
    layers: str | list[str] = "all"

    _param_snapshot: dict[str, "torch.Tensor"] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def name(self) -> str:
        return "param_drift"

    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        if step % self.checkpoint_interval != 0:
            return {}

        model = kwargs.get("model")
        if model is None:
            return {}

        import torch
        metrics: dict[str, Any] = {}
        alerts: list[dict] = []

        for param_name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if self.layers != "all" and not any(pat in param_name for pat in self.layers):
                continue

            w = param.detach().float()

            if param_name in self._param_snapshot:
                snap = self._param_snapshot[param_name]
                delta_norm = (w - snap).norm(p="fro").item()
                base_norm  = snap.norm(p="fro").item() + 1e-10
                drift = delta_norm / base_norm
                # Emit a per-layer key and also a grouped key by module block
                metrics[f"param_drift/{param_name}"] = drift

                # Alert on unusually large drift (weight teleportation / exploding updates)
                if drift > 0.5:
                    alerts.append({
                        "severity": "warning",
                        "layer": param_name,
                        "message": f"Large param drift in {param_name}: {drift:.3f} (>0.5)",
                    })

            # Always update snapshot so next interval is relative to current weights
            self._param_snapshot[param_name] = w.clone()

        if alerts:
            metrics["alerts"] = alerts
        return metrics

    def get_config(self) -> dict[str, Any]:
        return {
            "checkpoint_interval": self.checkpoint_interval,
            "layers": self.layers,
        }

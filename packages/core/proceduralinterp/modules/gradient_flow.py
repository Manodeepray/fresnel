"""
GradientFlowMonitor — per-layer gradient norm tracking via backward hooks.

Detects vanishing and exploding gradients, computes update-to-param ratios,
and feeds signals to the CircuitBreaker intervention system.

See system-design/01-training-dynamics.md §1.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from .base import InterpModule

if TYPE_CHECKING:
    import torch


@dataclass
class GradientFlowMonitor(InterpModule):
    """
    Args:
        explode_threshold:  grad_norm above this → critical alert (default 10.0)
        vanish_threshold:   grad_norm below this → warning (default 1e-7)
        track_snr:          also compute gradient signal-to-noise ratio
        freq:               emit metrics every N steps
    """

    explode_threshold: float = 10.0
    vanish_threshold: float = 1e-7
    track_snr: bool = False
    freq: int = 10

    # layer_name → grad norm captured in on_backward this step
    _grad_norms: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    # layer_name → history of grad norms (for SNR)
    _norm_history: dict[str, list[float]] = field(default_factory=dict, init=False, repr=False)

    @property
    def name(self) -> str:
        return "gradient_flow"

    def on_backward(self, layer_name: str, grad: "torch.Tensor", step: int) -> None:
        import torch
        g = grad.detach().float()
        self._grad_norms[layer_name] = g.norm().item()

        if self.track_snr:
            if layer_name not in self._norm_history:
                self._norm_history[layer_name] = []
            self._norm_history[layer_name].append(self._grad_norms[layer_name])
            if len(self._norm_history[layer_name]) > 100:
                self._norm_history[layer_name] = self._norm_history[layer_name][-100:]

    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        if not self._grad_norms or step % self.freq != 0:
            return {}

        metrics: dict[str, Any] = {}
        alerts: list[dict] = []
        norms = self._grad_norms

        # Per-layer grad norms
        for layer_name, norm in norms.items():
            metrics[f"grad_norm/{layer_name}"] = norm

        # Global grad norm (quadrature sum of all layer norms)
        global_norm = (sum(n ** 2 for n in norms.values()) ** 0.5)
        metrics["grad_norm/global"] = global_norm

        # Depth ratio: last hooked layer norm / first hooked layer norm
        layer_keys = list(norms.keys())
        if len(layer_keys) >= 2:
            first_norm = norms[layer_keys[0]]
            last_norm = norms[layer_keys[-1]]
            if first_norm > 1e-12:
                metrics["grad_norm/depth_ratio"] = last_norm / first_norm

        # SNR: mean / std of recent norms per layer
        if self.track_snr:
            for layer_name, history in self._norm_history.items():
                if len(history) >= 5:
                    import statistics
                    mu = statistics.mean(history)
                    sigma = statistics.stdev(history) + 1e-10
                    metrics[f"grad_snr/{layer_name}"] = mu / sigma

        # Alerts — check global norm
        if global_norm > self.explode_threshold:
            alerts.append({
                "severity": "critical",
                "layer": None,
                "message": f"Gradient explosion: global_norm={global_norm:.2f} > {self.explode_threshold}",
            })
        elif global_norm < self.vanish_threshold:
            alerts.append({
                "severity": "warning",
                "layer": None,
                "message": f"Gradient vanishing: global_norm={global_norm:.2e} < {self.vanish_threshold}",
            })

        # Per-layer vanishing check
        for layer_name, norm in norms.items():
            if norm < self.vanish_threshold:
                alerts.append({
                    "severity": "warning",
                    "layer": layer_name,
                    "message": f"Vanishing gradient in {layer_name}: norm={norm:.2e}",
                })

        if alerts:
            metrics["alerts"] = alerts

        # Clear for next step
        self._grad_norms = {}
        return metrics

    def get_config(self) -> dict[str, Any]:
        return {
            "explode_threshold": self.explode_threshold,
            "vanish_threshold": self.vanish_threshold,
            "track_snr": self.track_snr,
            "freq": self.freq,
        }

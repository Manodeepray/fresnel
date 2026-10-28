"""
EntropyTracker — monitors Shannon entropy of activations at each layer.

Detects: representation collapse, mode collapse, over-specialisation.

See system-design/01-training-dynamics.md §1.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from .base import InterpModule

if TYPE_CHECKING:
    import torch


@dataclass
class EntropyTracker(InterpModule):
    """
    Tracks activation entropy per layer per step.

    Args:
        layers:            "all" or list of layer name substrings to match
        freq:              log every N steps
        alert_threshold:   fractional drop that triggers a warning (default 0.30 = 30%)
        window:            rolling window size for smoothing
        collapse_threshold: entropy below baseline × factor → critical alert
    """

    layers: str | list[str] = "all"
    freq: int = 10
    alert_threshold: float = 0.30
    window: int = 100
    collapse_threshold: float = 0.50

    # Internal state — not part of public config
    _history: dict[str, list[float]] = field(default_factory=dict, init=False, repr=False)
    _baseline: dict[str, float] = field(default_factory=dict, init=False, repr=False)

    @property
    def name(self) -> str:
        return "entropy_tracker"

    def on_forward(self, layer_name: str, output: "torch.Tensor", step: int) -> None:
        import torch
        import torch.nn.functional as F

        if self.layers != "all":
            if not any(pat in layer_name for pat in self.layers):
                return

        # Work with the raw tensor (detach, no grad tracking)
        x = output.detach().float() if isinstance(output, torch.Tensor) else None
        if x is None:
            return

        # Flatten to (N, D) — average over batch+seq, keep feature dim
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.reshape(-1, x.shape[-1])   # (B*T, D)

        # Soft-normalise each vector to a probability distribution, then compute
        # Shannon entropy: H = -sum(p * log(p))
        # Using softmax so entropy is well-defined and scale-invariant
        p = F.softmax(x, dim=-1)              # (N, D)
        log_p = torch.log(p + 1e-10)
        entropy = -(p * log_p).sum(dim=-1)    # (N,)
        mean_entropy = entropy.mean().item()

        if layer_name not in self._history:
            self._history[layer_name] = []
        self._history[layer_name].append(mean_entropy)

        # Keep rolling window only
        if len(self._history[layer_name]) > self.window:
            self._history[layer_name] = self._history[layer_name][-self.window:]

    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        if step % self.freq != 0:
            return {}

        metrics: dict[str, Any] = {}
        alerts: list[dict] = []

        for layer_name, history in self._history.items():
            if not history:
                continue

            current = history[-1]
            metrics[f"entropy/{layer_name}"] = current

            # Set baseline from first N steps
            if layer_name not in self._baseline and len(history) >= 10:
                self._baseline[layer_name] = sum(history[:10]) / 10

            if layer_name in self._baseline:
                baseline = self._baseline[layer_name]
                drop = (baseline - current) / (baseline + 1e-8)

                if current < baseline * self.collapse_threshold:
                    alerts.append({
                        "severity": "critical",
                        "layer": layer_name,
                        "message": f"Entropy collapse: {current:.3f} < {self.collapse_threshold} × baseline {baseline:.3f}",
                    })
                elif drop > self.alert_threshold:
                    alerts.append({
                        "severity": "warning",
                        "layer": layer_name,
                        "message": f"Entropy drop {drop:.1%} in layer {layer_name}",
                    })

        if alerts:
            metrics["alerts"] = alerts

        return metrics

    def get_config(self) -> dict[str, Any]:
        return {
            "layers": self.layers,
            "freq": self.freq,
            "alert_threshold": self.alert_threshold,
            "window": self.window,
            "collapse_threshold": self.collapse_threshold,
        }

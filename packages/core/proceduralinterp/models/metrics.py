"""
Pydantic data models for metrics, steps, and alerts.

Used by MetricLogger, the API layer, and WebSocket streams.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field
import time


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Alert(BaseModel):
    severity: AlertSeverity
    module: str
    layer: str | None = None
    message: str
    step: int
    timestamp: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricPoint(BaseModel):
    """A single scalar metric value at one training step."""
    run_id: str
    step: int
    key: str                   # e.g. "loss", "entropy/layer_4", "grad_norm/attn"
    value: float
    timestamp: float = Field(default_factory=time.time)
    module: str | None = None  # which InterpModule produced this


class StepSummary(BaseModel):
    """Aggregated output from all modules after one optimizer step."""
    run_id: str
    step: int
    loss: float | None
    metrics: dict[str, float]
    alerts: list[Alert] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)

    @classmethod
    def from_module_outputs(
        cls,
        run_id: str,
        step: int,
        loss: float | None,
        module_outputs: dict[str, dict[str, Any]],
    ) -> "StepSummary":
        """Flatten per-module output dicts into a single StepSummary."""
        metrics: dict[str, float] = {}
        alerts: list[Alert] = []

        for module_name, output in module_outputs.items():
            raw_alerts = output.pop("alerts", [])
            for k, v in output.items():
                if isinstance(v, (int, float)):
                    metrics[k] = float(v)
            for a in raw_alerts:
                alerts.append(Alert(module=module_name, step=step, **a))

        return cls(
            run_id=run_id,
            step=step,
            loss=loss,
            metrics=metrics,
            alerts=alerts,
        )

"""Logging observer nodes.

Loggers are observers like any interp tool -- same protocol, same `every`
gating, same silent-failure guarantee. There is no privileged "logging" concept
in the runtime, which is what keeps the observer contract honest: if logging
needed a special case, the contract would be too weak for real analysis.
"""

from __future__ import annotations

from typing import ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import ObserverNode
from fresnel.registry import register_node
from fresnel.runtime.events import Capture

_STREAM_IN: dict[str, PortSpec] = {
    "steps": PortSpec(PortType.STEP_STREAM, required=True),
}


@register_node
class DuckDBLoggerNode(ObserverNode):
    """Persist step metrics to a local DuckDB file."""

    type: ClassVar[str] = "logging.duckdb"
    label: ClassVar[str] = "DuckDB Log"
    category: ClassVar[str] = "Logging"
    target: ClassVar[str] = "fresnel.logging.DuckDBLogger"
    doc: ClassVar[str] = (
        "Columnar metric storage in a single file. No server, which is what "
        "makes a FRESNEL run work with zero infrastructure."
    )

    requires: ClassVar[frozenset[Capture]] = frozenset({Capture.LOSS})
    inputs: ClassVar[dict[str, PortSpec]] = _STREAM_IN

    params: ClassVar[dict[str, ParamSpec]] = {
        "db": ParamSpec("path", default="runs.duckdb", doc="DuckDB file path"),
        "every": ParamSpec("int", default=1, min=1, doc="Log every N steps"),
        "flush_every": ParamSpec(
            "int",
            default=50,
            min=1,
            doc="Batch size before writing. Per-step inserts dominate step time "
            "on a small model.",
        ),
    }


@register_node
class WandBLoggerNode(ObserverNode):
    """Mirror step metrics to Weights & Biases."""

    type: ClassVar[str] = "logging.wandb"
    label: ClassVar[str] = "W&B"
    category: ClassVar[str] = "Logging"
    target: ClassVar[str] = "fresnel.logging.WandBLogger"
    doc: ClassVar[str] = (
        "Logs to an existing W&B project. FRESNEL does not replace W&B -- it "
        "sends the same scalars there and keeps the heavy interp artifacts local."
    )

    requires: ClassVar[frozenset[Capture]] = frozenset({Capture.LOSS})
    inputs: ClassVar[dict[str, PortSpec]] = _STREAM_IN

    params: ClassVar[dict[str, ParamSpec]] = {
        "project": ParamSpec("str", default="fresnel", doc="W&B project name"),
        "run_name": ParamSpec("str", doc="Defaults to the FRESNEL run id"),
        "entity": ParamSpec("str", doc="W&B team or username"),
        "every": ParamSpec("int", default=1, min=1),
        "mode": ParamSpec(
            "choice",
            default="online",
            choices=("online", "offline", "disabled"),
            doc="'disabled' keeps the node wired without sending anything",
        ),
    }

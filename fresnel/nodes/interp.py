"""Interpretability observer nodes.

v1 ships exactly one, and that restraint is deliberate: a single interp tool
taken all the way through storage, the API and the canvas proves the
architecture, whereas six half-wired ones prove nothing.
"""

from __future__ import annotations

from typing import ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import ObserverNode
from fresnel.registry import register_node
from fresnel.runtime.events import Capture


@register_node
class LogitLensNode(ObserverNode):
    """Decode every layer's residual stream through the unembedding."""

    type: ClassVar[str] = "interp.logit_lens"
    label: ClassVar[str] = "Logit Lens"
    category: ClassVar[str] = "Interpretability"
    target: ClassVar[str] = "fresnel.interp.LogitLens"
    doc: ClassVar[str] = (
        "Projects each layer's residual stream through the unembedding matrix to "
        "see what the model would predict if it stopped at that layer. Reveals "
        "where in depth a prediction is formed. Naive logit lens is unreliable "
        "on some architectures -- see the Tuned Lens paper before trusting it."
    )

    # The capture declaration. This is what lets the training loop install
    # forward hooks only on the steps this observer actually fires.
    requires: ClassVar[frozenset[Capture]] = frozenset(
        {Capture.ACTIVATIONS, Capture.LOGITS}
    )

    inputs: ClassVar[dict[str, PortSpec]] = {
        "steps": PortSpec(PortType.STEP_STREAM, required=True),
    }

    outputs: ClassVar[dict[str, PortSpec]] = {
        "metrics": PortSpec(
            PortType.METRIC_SERIES,
            required=False,
            doc="Per-layer agreement with the final prediction",
        ),
    }

    params: ClassVar[dict[str, ParamSpec]] = {
        "every": ParamSpec(
            "int",
            default=50,
            min=1,
            doc="Fire every N steps. Higher is cheaper -- hooks are only live "
            "on steps where this fires.",
        ),
        "top_k": ParamSpec(
            "int", default=5, min=1, max=50, doc="Tokens to record per layer"
        ),
        "position": ParamSpec(
            "int", default=-1, doc="Sequence position to decode; -1 is the last"
        ),
        "layers": ParamSpec(
            "choice",
            default="all",
            choices=("all", "even", "last_half"),
            doc="Which layers to decode",
        ),
        "save_artifacts": ParamSpec(
            "bool",
            default=True,
            doc="Write the full per-layer grid to disk as .npy",
        ),
    }

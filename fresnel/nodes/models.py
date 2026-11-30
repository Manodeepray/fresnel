"""Model nodes."""

from __future__ import annotations

from typing import ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import TransformNode
from fresnel.registry import register_node


@register_node
class NanoGPTNode(TransformNode):
    """A small GPT, sized from params, vocab taken from the dataset."""

    type: ClassVar[str] = "models.nano_gpt"
    label: ClassVar[str] = "NanoGPT"
    category: ClassVar[str] = "Models"
    target: ClassVar[str] = "fresnel.models.nano_gpt"
    doc: ClassVar[str] = (
        "Decoder-only transformer with weight-tied embeddings. Small enough to "
        "train on CPU, which is what makes the whole pipeline testable."
    )

    inputs: ClassVar[dict[str, PortSpec]] = {
        "dataset": PortSpec(
            PortType.DATASET,
            required=True,
            doc="Supplies vocab_size so the head matches the tokenizer",
        ),
    }

    outputs: ClassVar[dict[str, PortSpec]] = {
        "model": PortSpec(PortType.MODEL, doc="Initialized model"),
    }

    params: ClassVar[dict[str, ParamSpec]] = {
        "n_layer": ParamSpec("int", default=4, min=1, max=48),
        "n_head": ParamSpec("int", default=4, min=1, max=32),
        "d_model": ParamSpec("int", default=128, min=16, max=4096),
        "block_size": ParamSpec("int", default=128, min=8, max=4096),
        "dropout": ParamSpec("float", default=0.0, min=0.0, max=0.9),
        "device": ParamSpec(
            "device",
            default="cpu",
            doc="Where to load the model: cpu, cuda:N, mps, auto",
        ),
        "seed": ParamSpec("int", default=1337, doc="Weight initialization seed"),
    }


@register_node
class FromCheckpointNode(TransformNode):
    """Load a model saved by an earlier run -- how one stage feeds the next."""

    type: ClassVar[str] = "models.from_checkpoint"
    label: ClassVar[str] = "Load Checkpoint"
    category: ClassVar[str] = "Models"
    target: ClassVar[str] = "fresnel.models.from_checkpoint"
    doc: ClassVar[str] = (
        "Rebuilds a model from a FRESNEL checkpoint. Use 'run:<run_id>' for a "
        "run's final checkpoint, or 'run:<run_id>/<tag>' for a specific one. "
        "This is how an SFT run feeds a DPO or GRPO run."
    )
    outputs: ClassVar[dict[str, PortSpec]] = {
        "model": PortSpec(PortType.MODEL, doc="Model with trained weights"),
    }
    params: ClassVar[dict[str, ParamSpec]] = {
        "path": ParamSpec(
            "str", required=True, doc="Checkpoint path or run:<run_id>[/<tag>]"
        ),
        "device": ParamSpec(
            "device",
            default="cpu",
            doc="Where to load the model: cpu, cuda:N, mps, auto",
        ),
    }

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
            "choice",
            default="cpu",
            choices=("cpu", "cuda", "mps", "auto"),
            doc="Where to place the model",
        ),
        "seed": ParamSpec("int", default=1337, doc="Weight initialization seed"),
    }

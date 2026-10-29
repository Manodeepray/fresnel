"""Dataset nodes."""

from __future__ import annotations

from typing import ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import TransformNode
from fresnel.registry import register_node


@register_node
class CharDatasetNode(TransformNode):
    """Character-level dataset from a plain text file."""

    type: ClassVar[str] = "data.char_dataset"
    label: ClassVar[str] = "Char Dataset"
    category: ClassVar[str] = "Data"
    target: ClassVar[str] = "fresnel.data.char_dataset"
    doc: ClassVar[str] = (
        "Character-level tokenization of a text file. No tokenizer to download, "
        "which makes it the fastest path to a running experiment."
    )

    outputs: ClassVar[dict[str, PortSpec]] = {
        "dataset": PortSpec(PortType.DATASET, doc="Tokenized character dataset"),
    }

    params: ClassVar[dict[str, ParamSpec]] = {
        "path": ParamSpec("path", required=True, doc="Path to a UTF-8 text file"),
        "block_size": ParamSpec(
            "int", default=128, min=8, max=4096, doc="Context length in tokens"
        ),
        "split": ParamSpec(
            "float", default=0.9, min=0.5, max=1.0, doc="Fraction used for training"
        ),
    }

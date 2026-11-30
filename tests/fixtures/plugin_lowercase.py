"""Example plugin: a lowercased char dataset plus an Inspector function."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import TransformNode
from fresnel.registry import register_node


def lowercase_chars(path: str, block_size: int = 128, device: str = "inherit") -> Any:
    """Char dataset over a lowercased copy of `path` (smaller vocabulary)."""
    from fresnel.data import char_dataset

    src = Path(path)
    out = src.with_name(src.stem + ".lower.txt")
    out.write_text(src.read_text(encoding="utf-8").lower(), encoding="utf-8")
    return char_dataset(out, block_size=block_size, device=device)


def inspect_norms(model: Any, text: str = "12+07=") -> dict[str, Any]:
    """Residual-stream norm after each layer at the last position."""
    cache = model.run(model.encode(text))
    return {"norms": [float(h[0, -1].norm()) for h in cache.resid()]}


@register_node
class LowercaseChars(TransformNode):
    """Character dataset with the text lowercased first."""

    type: ClassVar[str] = "plugin.lowercase_chars"
    label: ClassVar[str] = "Lowercase Chars"
    category: ClassVar[str] = "Data"
    target: ClassVar[str] = "fresnel_plugins.lowercase.lowercase_chars"
    doc: ClassVar[str] = "Char dataset over lowercased text."
    outputs: ClassVar[dict[str, PortSpec]] = {
        "dataset": PortSpec(PortType.DATASET, doc="Tokenized character dataset"),
    }
    params: ClassVar[dict[str, ParamSpec]] = {
        "path": ParamSpec("path", required=True, doc="Path to a UTF-8 text file"),
        "block_size": ParamSpec("int", default=128, min=8, max=4096),
        "device": ParamSpec("device", default="inherit"),
    }

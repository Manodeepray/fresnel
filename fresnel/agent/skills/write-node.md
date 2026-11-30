---
name: write-node
description: Add a new node type or Inspector function as a plugin (library function + node declaration + test).
---
A plugin is one Python module, installed with `write_node(name, code, test_code)`.
The user approves it; it is imported and tested in a separate process first and
only installed if that passes. Rules:

- Put the real work in a plain function. The node is a thin declaration whose
  `target` is `"fresnel_plugins.<name>.<function>"`.
- Copy the shape of an existing node (see below). Keep imports of torch inside
  the function or at module top; the plugin may use anything FRESNEL has.
- An Inspector extension is a function `inspect_<what>(model, **kwargs) -> dict`
  taking an Inspector adapter (`ad.model`, `ad.encode`, `ad.decode`,
  `ad.run(tokens)` -> cache with `cache.resid()` and `cache[(site, layer)]`, `ad.layer_modules()`); return JSON-able data.
- Always include a pytest test that calls the function on a tiny input.

A complete, tested example (installed as plugin `lowercase`):

```python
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
```

Read a real node first with `read_node_source(type)` to match ports and kinds
exactly; `list_plugins` shows what is installed and any import errors.

"""Codegen support types: name allocation, import collection, emission.

These live in their own module rather than in `compile.py` to break a cycle:
`nodes.base` needs `EmitContext` to type its `emit()` method, and `compile`
needs `nodes.base` to walk the graph. Both depend on this module; it depends on
neither.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field

_NON_IDENT = re.compile(r"[^0-9a-zA-Z_]+")


def to_identifier(hint: str) -> str:
    """Turn an arbitrary string into a legal, readable Python identifier."""
    name = _NON_IDENT.sub("_", hint).strip("_").lower()
    if not name or name[0].isdigit():
        name = f"x_{name}" if name else "x"
    if keyword.iskeyword(name) or keyword.issoftkeyword(name):
        name = f"{name}_"
    return name


class NameAllocator:
    """Hands out unique identifiers for the generated script.

    Readability matters here: these names are what a researcher reads after
    pressing Eject. `dataset`, `dataset_2` beats `v1`, `v2`.
    """

    def __init__(self) -> None:
        self._taken: set[str] = set()

    def allocate(self, hint: str) -> str:
        base = to_identifier(hint)
        if base not in self._taken:
            self._taken.add(base)
            return base
        n = 2
        while f"{base}_{n}" in self._taken:
            n += 1
        name = f"{base}_{n}"
        self._taken.add(name)
        return name

    def reserve(self, *names: str) -> None:
        self._taken.update(names)


class ImportCollector:
    """Collects imports across every node, then renders one deduped block.

    Nodes ask for what they need as they emit; ordering and deduplication are
    handled once, centrally, so emitted fragments never carry import lines.
    """

    def __init__(self) -> None:
        self._modules: set[str] = set()
        self._from: dict[str, set[str]] = {}

    def require(self, module: str, symbol: str | None = None) -> str:
        """Record an import and return the expression to reference it by.

        `require("fresnel")` -> `"fresnel"` and emits `import fresnel`.
        `require("pathlib", "Path")` -> `"Path"` and emits `from pathlib import Path`.
        """
        if symbol is None:
            self._modules.add(module)
            return module
        self._from.setdefault(module, set()).add(symbol)
        return symbol

    def require_dotted(self, dotted: str) -> str:
        """Record whatever import makes a dotted path like `a.b.c` resolvable.

        Imports the root package and returns the full path unchanged, so
        generated code reads `fresnel.data.char_dataset(...)` rather than a
        thicket of `from` imports.
        """
        root = dotted.split(".", 1)[0]
        self._modules.add(root)
        return dotted

    def render(self) -> str:
        lines = [f"import {m}" for m in sorted(self._modules)]
        lines += [
            f"from {m} import {', '.join(sorted(s))}"
            for m, s in sorted(self._from.items())
        ]
        return "\n".join(lines)


@dataclass(slots=True)
class Emission:
    """What a node contributes to the generated script.

    `outputs` maps each output port name to the variable the emitted code bound
    it to, so downstream nodes know what to reference.
    """

    code: str
    outputs: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class EmitContext:
    """Everything a node needs in order to emit its own line of the script.

    A node sees only its own resolved params, the variable names feeding its
    inputs, and shared allocators. It cannot see the rest of the graph -- that
    restriction is what keeps node declarations thin.
    """

    node_id: str
    params: dict[str, object]
    inputs: dict[str, str]
    names: NameAllocator
    imports: ImportCollector
    var_name: str | None = None
    """A variable name the compiler already allocated for this node, if any.

    Set for the stages of a multi-stage graph, where the stage is referred to by
    name (`pipeline.stage("sft")`) before its own line is emitted.
    """
    extra: dict[str, str] = field(default_factory=dict)
    """Expressions the compiler injects that are not graph edges.

    Used for things the graph implies rather than states: the observers list
    assembled for a `ProcessNode`, or the control-channel expression. Values are
    already-rendered Python source, not literals.
    """

    def var(self, hint: str) -> str:
        return self.names.allocate(hint)

    def require_import(self, module: str, symbol: str | None = None) -> str:
        return self.imports.require(module, symbol)

    def literal(self, value: object) -> str:
        """Render a param value as a Python literal.

        `repr` is correct and safe for the scalar types `ParamSpec` permits;
        anything else is a bug in the param system rather than something to
        paper over here.
        """
        if isinstance(value, str | int | float | bool | None):
            return repr(value)
        raise TypeError(f"cannot emit {type(value).__name__} as a literal")

    def call(
        self,
        target: str,
        kwargs: dict[str, str],
        positional: list[str] | None = None,
    ) -> str:
        """Render `target(a, b, k=v, ...)`, wrapping across lines when long.

        `positional` holds already-rendered expressions passed without a
        keyword. Both lists are assembled here rather than post-processed, so a
        param value that happens to contain `foo=` cannot corrupt the call.
        """
        path = self.imports.require_dotted(target)
        parts = list(positional or []) + [f"{k}={v}" for k, v in kwargs.items()]
        if not parts:
            return f"{path}()"
        flat = f"{path}({', '.join(parts)})"
        if len(flat) <= 88 and "\n" not in flat:
            return flat
        body = "".join(f"    {p},\n" for p in parts)
        return f"{path}(\n{body})"

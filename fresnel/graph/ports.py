"""Port and param types -- the vocabulary every other FRESNEL module speaks.

This module is the leaf of the dependency graph: it imports nothing from the
rest of `fresnel` except `fresnel.errors`. The registry, node declarations,
graph validation and codegen are all built on these types.

Two concepts that are easy to conflate, and must not be:

* A **port** is an edge between nodes. It carries a Python object, and in the
  generated script it becomes a **variable**.
* A **param** is a scalar configured on one node. It renders in the canvas
  inspector, and in the generated script it becomes a **literal**.

That difference is why they get separate types rather than one "input" type:
ports are resolved by graph topology, params by the user typing in a box.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, cast, get_args

from fresnel.errors import ParamError, SpecError


class PortType(StrEnum):
    """What flows along an edge.

    `StrEnum` rather than `Enum` because these values round-trip through
    `graph.json` and through the `GET /nodes` payload that drives the canvas
    palette. A `StrEnum` member *is* a `str`, so `json.dumps` handles it with no
    custom encoder; a plain `Enum` would need one at every boundary.
    """

    DATASET = "dataset"
    TOKENIZER = "tokenizer"
    MODEL = "model"
    OPTIMIZER = "optimizer"
    STEP_STREAM = "step_stream"
    METRIC_SERIES = "metric_series"
    CHECKPOINT = "checkpoint"
    ACTIVATIONS = "activations"
    ARTIFACT = "artifact"
    REWARD = "reward"


@dataclass(frozen=True, slots=True)
class PortSpec:
    """Declares one input or output socket on a node.

    Frozen because these live in `ClassVar` mappings on node classes -- shared,
    class-level, process-wide state. A mutable spec could be edited through one
    node class and silently change another's declaration.
    """

    type: PortType
    required: bool = True
    doc: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.type, PortType):
            raise SpecError(f"port type must be a PortType, got {self.type!r}")


ParamKind = Literal["int", "float", "str", "bool", "choice", "path", "device"]

_NUMERIC: frozenset[str] = frozenset({"int", "float"})

# Accepted Python types per kind. `int` deliberately excludes `bool` even though
# `bool` subclasses `int` in Python -- accepting `True` for an `int` param would
# emit `n_layer=True` into the generated script.
_PY_TYPES: dict[str, tuple[type, ...]] = {
    "int": (int,),
    "float": (int, float),
    "str": (str,),
    "bool": (bool,),
    "choice": (str,),
    "path": (str,),
    "device": (str,),
}

#: Values a `device` param accepts. The canvas offers the server's real devices
#: (`GET /api/system/devices`); this is the syntax check. Meanings are in
#: `fresnel/lib/devices.py`.
DEVICE_PATTERN = re.compile(r"^(inherit|auto|cpu|mps|cuda(:\d+)?)$")


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """Declares one scalar knob on a node.

    This is a **tagged record**: `choices` is meaningful only when
    `type == "choice"`, and `min`/`max` only for numeric types. We keep it as
    one class with `__post_init__` validation rather than a subclass per kind,
    because the canvas wants param specs to be uniformly shaped JSON -- a
    class-per-kind design pushes a discriminated union into the API payload and
    into the inspector's rendering logic. The cost is that validity is enforced
    at construction instead of by the type checker.

    `required=True` and a non-`None` `default` are mutually exclusive. They are
    separate fields rather than `default=None` meaning "required", because a
    param can legitimately default to `None` (an optional seed, say).
    """

    type: ParamKind
    default: Any = None
    required: bool = False
    choices: tuple[str, ...] | None = None
    min: float | None = None
    max: float | None = None
    doc: str = ""

    def __post_init__(self) -> None:
        if self.type not in get_args(ParamKind):
            raise SpecError(f"unknown param type {self.type!r}")

        if self.required and self.default is not None:
            raise SpecError("a required param cannot also carry a default")

        if self.type == "choice":
            if not self.choices:
                raise SpecError("a 'choice' param needs a non-empty `choices`")
            if not all(isinstance(c, str) for c in self.choices):
                raise SpecError("`choices` entries must be strings")
            if len(set(self.choices)) != len(self.choices):
                raise SpecError("`choices` contains duplicates")
        elif self.choices is not None:
            raise SpecError(f"`choices` is only valid for 'choice', not {self.type!r}")

        if self.type not in _NUMERIC and (self.min is not None or self.max is not None):
            raise SpecError(f"`min`/`max` are only valid for {sorted(_NUMERIC)}")

        if self.min is not None and self.max is not None and self.min > self.max:
            raise SpecError(f"min ({self.min}) exceeds max ({self.max})")

        if self.default is not None:
            try:
                self.check(self.default)
            except ParamError as exc:
                raise SpecError(f"invalid default: {exc}") from exc

    def check(self, value: Any) -> None:
        """Validate a concrete value. Raises `ParamError` on a bad value.

        Lives here rather than in `graph.validate` because these constraints are
        intrinsic to the spec; validation just calls it once per param.
        """
        if value is None:
            if self.required:
                raise ParamError("value is required")
            return

        allowed = _PY_TYPES[self.type]
        if not isinstance(value, allowed) or (
            self.type != "bool" and isinstance(value, bool)
        ):
            names = " or ".join(t.__name__ for t in allowed)
            raise ParamError(f"expected {names}, got {type(value).__name__}")

        if self.type == "device" and not DEVICE_PATTERN.match(str(value)):
            raise ParamError(
                f"{value!r} is not a device (inherit, auto, cpu, mps, cuda, cuda:N)"
            )

        if self.type == "choice" and self.choices and value not in self.choices:
            raise ParamError(f"{value!r} is not one of {list(self.choices)}")

        if self.type in _NUMERIC:
            # The isinstance guard above already proved this is int or float;
            # mypy narrows `value` to `object` and cannot see it.
            numeric = float(cast("float", value))
            if self.min is not None and numeric < self.min:
                raise ParamError(f"{value} is below minimum {self.min}")
            if self.max is not None and numeric > self.max:
                raise ParamError(f"{value} is above maximum {self.max}")

    def resolve(self, value: Any) -> Any:
        """Return `value` if given, else the default. Validates either way."""
        effective = self.default if value is None else value
        self.check(effective)
        return effective

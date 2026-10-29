"""The node registry -- FRESNEL's expandability mechanism.

Adding a capability means writing a library function and a small declaration
decorated with `@register_node`. Nothing else changes: no dispatch table to
edit, no frontend code, no `if/elif` chain growing by one branch per feature.
The canvas palette is built from this registry, so a registered node appears in
the UI with no TypeScript written at all.

This is the same pattern as `timm`'s `@register_model` and `transformers`' auto
classes, and it is worth understanding why they all converge on it: a registry
inverts the dependency. A central dispatcher has to know about every
implementation, so every addition edits a shared file and every contributor
conflicts with every other. With a registry, implementations know about the
registry instead, and additions touch only new files.

Import-time registration has one real cost -- a node is only registered if its
module gets imported -- which `load_builtin_nodes()` handles for the nodes that
ship with FRESNEL.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, TypeVar

from fresnel.errors import RegistryError

if TYPE_CHECKING:
    from fresnel.nodes.base import Node, NodeDescriptor

_REGISTRY: dict[str, type[Node]] = {}

_BUILTIN_MODULES: tuple[str, ...] = (
    "fresnel.nodes.data",
    "fresnel.nodes.models",
    "fresnel.nodes.train",
    "fresnel.nodes.interp",
    "fresnel.nodes.logging",
)

N = TypeVar("N", bound="type[Node]")


def register_node(cls: N) -> N:
    """Register a node declaration. Use as a decorator.

    Validates the declaration immediately and raises `SpecError` on anything
    malformed, so a bad node fails at import rather than when a user presses
    Run.
    """
    cls.check_declaration()

    existing = _REGISTRY.get(cls.type)
    if existing is not None and existing is not cls:
        raise RegistryError(
            f"node type {cls.type!r} is already registered by "
            f"{existing.__module__}.{existing.__qualname__}"
        )

    _REGISTRY[cls.type] = cls
    return cls


def get_node(type_name: str) -> type[Node]:
    """Look up a registered node class by its dotted type name."""
    try:
        return _REGISTRY[type_name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "<none registered>"
        raise RegistryError(
            f"unknown node type {type_name!r}. Registered: {known}"
        ) from None


def has_node(type_name: str) -> bool:
    return type_name in _REGISTRY


def all_nodes() -> Mapping[str, type[Node]]:
    """Every registered node, keyed by type name. Read-only view."""
    return dict(_REGISTRY)


def iter_nodes() -> Iterator[type[Node]]:
    yield from _REGISTRY.values()


def palette() -> dict[str, list[dict[str, object]]]:
    """Category -> node descriptors, JSON-ready, for `GET /nodes`.

    The canvas renders its palette entirely from this, which is what makes a new
    node appear in the UI without touching the frontend.
    """
    load_builtin_nodes()
    groups: dict[str, list[dict[str, object]]] = {}
    for cls in sorted(_REGISTRY.values(), key=lambda c: (c.category, c.label)):
        groups.setdefault(cls.category, []).append(cls.descriptor().to_dict())
    return groups


def descriptors() -> list[NodeDescriptor]:
    load_builtin_nodes()
    return [cls.descriptor() for cls in _REGISTRY.values()]


def load_builtin_nodes() -> None:
    """Import the node modules that ship with FRESNEL.

    Idempotent -- `importlib.import_module` is cached, and `register_node`
    tolerates re-registering the identical class.
    """
    for module in _BUILTIN_MODULES:
        importlib.import_module(module)


def clear_registry() -> None:
    """Empty the registry. Tests only."""
    _REGISTRY.clear()

"""The graph document: FRESNEL's experiment definition.

A graph is the thing that gets saved, versioned, diffed and shared. It is plain
JSON on purpose -- a researcher should be able to read a diff of an experiment
in a pull request.

One rule worth stating explicitly: `pos` is UI-only and must never influence
compilation. Dragging a node across the canvas changes the file but cannot
change what the experiment does. Keeping presentation out of semantics is what
lets the canvas and the compiler evolve independently.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fresnel.errors import GraphError

SCHEMA_VERSION = "0.1"


@dataclass(frozen=True, slots=True)
class PortRef:
    """One end of an edge: a node and one of its ports."""

    node: str
    port: str

    def to_list(self) -> list[str]:
        return [self.node, self.port]

    @classmethod
    def parse(cls, raw: Any, *, where: str) -> PortRef:
        if not isinstance(raw, list | tuple) or len(raw) != 2:
            raise GraphError(f"{where}: expected [node_id, port], got {raw!r}")
        node, port = raw
        if not isinstance(node, str) or not isinstance(port, str):
            raise GraphError(f"{where}: node id and port must be strings, got {raw!r}")
        return cls(node=node, port=port)

    def __str__(self) -> str:
        return f"{self.node}.{self.port}"


@dataclass(frozen=True, slots=True)
class Edge:
    """A directed connection from one node's output to another's input."""

    src: PortRef
    dst: PortRef

    def to_dict(self) -> dict[str, Any]:
        return {"from": self.src.to_list(), "to": self.dst.to_list()}

    @classmethod
    def from_dict(cls, raw: Any, *, index: int) -> Edge:
        where = f"edges[{index}]"
        if not isinstance(raw, dict):
            raise GraphError(f"{where}: expected an object, got {type(raw).__name__}")
        if "from" not in raw or "to" not in raw:
            raise GraphError(f"{where}: needs both 'from' and 'to'")
        return cls(
            src=PortRef.parse(raw["from"], where=f"{where}.from"),
            dst=PortRef.parse(raw["to"], where=f"{where}.to"),
        )


@dataclass(frozen=True, slots=True)
class NodeInstance:
    """One placed node: an id, a registered type, and its param values.

    This is distinct from the node *class* in `fresnel.nodes`. The class is the
    declaration ("a logit lens has these ports and these knobs"); the instance
    is a placement ("this particular logit lens, with every=50").
    """

    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    pos: tuple[float, float] = (0.0, 0.0)
    title: str | None = None
    """Optional user-supplied label, shown instead of the node's default."""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "params": dict(self.params),
            "pos": list(self.pos),
        }
        if self.title:
            out["title"] = self.title
        return out

    @classmethod
    def from_dict(cls, raw: Any, *, index: int) -> NodeInstance:
        where = f"nodes[{index}]"
        if not isinstance(raw, dict):
            raise GraphError(f"{where}: expected an object, got {type(raw).__name__}")
        for key in ("id", "type"):
            if not isinstance(raw.get(key), str) or not raw[key]:
                raise GraphError(f"{where}: '{key}' must be a non-empty string")

        params = raw.get("params", {})
        if not isinstance(params, dict):
            raise GraphError(f"{where}.params: expected an object")

        pos = raw.get("pos", [0.0, 0.0])
        if not isinstance(pos, list | tuple) or len(pos) != 2:
            raise GraphError(f"{where}.pos: expected [x, y]")
        try:
            xy = (float(pos[0]), float(pos[1]))
        except (TypeError, ValueError) as exc:
            raise GraphError(f"{where}.pos: coordinates must be numbers") from exc

        title = raw.get("title")
        if title is not None and not isinstance(title, str):
            raise GraphError(f"{where}.title: expected a string")

        return cls(
            id=raw["id"], type=raw["type"], params=dict(params), pos=xy, title=title
        )


@dataclass(slots=True)
class Graph:
    """A complete experiment definition."""

    id: str
    name: str = ""
    nodes: list[NodeInstance] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    created_at: str | None = None
    fresnel_version: str = SCHEMA_VERSION

    # -- lookup ---------------------------------------------------------------

    def node(self, node_id: str) -> NodeInstance:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise GraphError(f"no node with id {node_id!r}")

    def has_node(self, node_id: str) -> bool:
        return any(n.id == node_id for n in self.nodes)

    def incoming(self, node_id: str) -> Iterator[Edge]:
        """Edges terminating at `node_id`."""
        return (e for e in self.edges if e.dst.node == node_id)

    def outgoing(self, node_id: str) -> Iterator[Edge]:
        """Edges originating at `node_id`."""
        return (e for e in self.edges if e.src.node == node_id)

    def inputs_of(self, node_id: str) -> dict[str, PortRef]:
        """Input port name -> the output port feeding it."""
        return {e.dst.port: e.src for e in self.incoming(node_id)}

    def consumers_of(self, node_id: str, port: str) -> list[NodeInstance]:
        """Nodes reading `node_id.port`."""
        return [
            self.node(e.dst.node) for e in self.outgoing(node_id) if e.src.port == port
        ]

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "fresnel_version": self.fresnel_version,
            "id": self.id,
            "name": self.name,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }
        if self.created_at:
            out["created_at"] = self.created_at
        return out

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    @classmethod
    def from_dict(cls, raw: Any) -> Graph:
        if not isinstance(raw, dict):
            raise GraphError(f"graph must be an object, got {type(raw).__name__}")

        version = raw.get("fresnel_version", SCHEMA_VERSION)
        if not isinstance(version, str):
            raise GraphError("'fresnel_version' must be a string")
        if version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
            raise GraphError(
                f"graph schema {version!r} is incompatible with "
                f"{SCHEMA_VERSION!r} -- major versions differ"
            )

        graph_id = raw.get("id")
        if not isinstance(graph_id, str) or not graph_id:
            raise GraphError("'id' must be a non-empty string")

        nodes_raw = raw.get("nodes", [])
        edges_raw = raw.get("edges", [])
        if not isinstance(nodes_raw, list):
            raise GraphError("'nodes' must be an array")
        if not isinstance(edges_raw, list):
            raise GraphError("'edges' must be an array")

        return cls(
            id=graph_id,
            name=raw.get("name", "") or "",
            nodes=[NodeInstance.from_dict(n, index=i) for i, n in enumerate(nodes_raw)],
            edges=[Edge.from_dict(e, index=i) for i, e in enumerate(edges_raw)],
            created_at=raw.get("created_at"),
            fresnel_version=version,
        )

    @classmethod
    def from_json(cls, text: str) -> Graph:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GraphError(f"invalid JSON: {exc}") from exc
        return cls.from_dict(raw)

    @classmethod
    def load(cls, path: str | Path) -> Graph:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as exc:
            raise GraphError(f"cannot read {p}: {exc}") from exc
        return cls.from_json(text)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def with_name(self, name: str) -> Graph:
        return replace(self, name=name)

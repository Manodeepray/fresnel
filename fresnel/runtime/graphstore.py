"""Graph persistence (moved here from `api/store.py` on 2026-11-30 so the agent
tools in `fresnel/agent/` can use it without importing from the API layer).

A directory of JSON files, not a database. Graphs are small, there are tens of
them, and they are the one artifact a user might want to read, diff, email or
commit. A Postgres row would make all of that worse and would break the
zero-infrastructure promise for no benefit.

If this ever needs real multi-user concurrency, that is the moment to introduce
a database -- not before.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fresnel.errors import GraphError
from fresnel.graph.schema import Graph
from fresnel.runtime.control import home_dir

#: Bundled example graphs (repo `examples/graphs/`). Read-only: they appear in
#: the list and open like any graph; saving one writes a copy into the user's
#: own graph directory, which then shadows the example.
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "graphs"


class GraphStore:
    """File-backed graph storage."""

    def __init__(
        self,
        home: Path | str | None = None,
        examples: Path | str | None = EXAMPLES_DIR,
    ) -> None:
        base = home_dir(home)
        self.root = base / "graphs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.examples = Path(examples) if examples is not None else None

    def _example_paths(self) -> dict[str, Path]:
        """Example graphs keyed by graph id (the id inside the file)."""
        if self.examples is None or not self.examples.is_dir():
            return {}
        out: dict[str, Path] = {}
        for path in sorted(self.examples.glob("*.json")):
            try:
                out[Graph.load(path).id] = path
            except GraphError:
                continue
        return out

    def path_for(self, graph_id: str) -> Path:
        # Graph ids arrive from HTTP, so a traversal attempt like "../../etc" has
        # to be rejected rather than resolved.
        if (
            not graph_id
            or "/" in graph_id
            or "\\" in graph_id
            or graph_id.startswith(".")
        ):
            raise GraphError(f"invalid graph id {graph_id!r}")
        return self.root / f"{graph_id}.json"

    def exists(self, graph_id: str) -> bool:
        return self.path_for(graph_id).is_file()

    def get(self, graph_id: str) -> Graph:
        path = self.path_for(graph_id)
        if path.is_file():
            return Graph.load(path)
        example = self._example_paths().get(graph_id)
        if example is None:
            raise GraphError(f"no graph {graph_id!r}")
        return Graph.load(example)

    def save(self, graph: Graph) -> Graph:
        if not graph.created_at:
            graph.created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        graph.save(self.path_for(graph.id))
        return graph

    def delete(self, graph_id: str) -> None:
        self.path_for(graph_id).unlink(missing_ok=True)

    def list(self) -> list[dict[str, Any]]:
        """Summaries, newest first. Enough for a gallery without loading each graph."""
        out: list[dict[str, Any]] = []
        own = {p.stem for p in self.root.glob("*.json")}
        for gid, path in self._example_paths().items():
            if gid in own:
                continue
            graph = Graph.load(path)
            out.append(
                {
                    "id": graph.id,
                    "name": f"example · {graph.name}",
                    "created_at": graph.created_at,
                    "nodes": len(graph.nodes),
                    "edges": len(graph.edges),
                    "updated_at": 0.0,
                    "example": True,
                }
            )
        for path in self.root.glob("*.json"):
            try:
                graph = Graph.load(path)
            except GraphError:
                continue
            out.append(
                {
                    "id": graph.id,
                    "name": graph.name,
                    "created_at": graph.created_at,
                    "nodes": len(graph.nodes),
                    "edges": len(graph.edges),
                    "updated_at": path.stat().st_mtime,
                }
            )
        # Own graphs newest first, examples after them.
        out.sort(key=lambda g: g["updated_at"], reverse=True)
        return out

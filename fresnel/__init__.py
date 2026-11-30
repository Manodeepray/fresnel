"""FRESNEL -- a visual IDE for training and interpretability experiments.

The public surface is deliberately the same thing generated scripts call:

    import fresnel

    dataset = fresnel.data.char_dataset(path="corpus.txt", block_size=128)
    model = fresnel.models.nano_gpt(dataset, n_layer=4, d_model=128)
    run = fresnel.train.loop(model, dataset, steps=500,
                             observers=[fresnel.interp.LogitLens(every=50)])
    run.start()

That is not a coincidence -- it is the point. Codegen emits ordinary calls into
this namespace, so the generated script is something a person could have written
and the library is fully usable by someone who never opens the canvas.

Submodules load lazily, via the module `__getattr__` hook in PEP 562. `import
fresnel` must stay cheap, because the API process builds the node palette and has
no torch installed; touching `fresnel.models` is what pulls torch in. Without
this, importing the registry would drag the entire ML stack into a web server.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

_LAZY: dict[str, str] = {
    "data": "fresnel.data",
    "models": "fresnel.models",
    "train": "fresnel.train",
    "interp": "fresnel.interp",
    "logging": "fresnel.logging",
    "rewards": "fresnel.rewards",
    "inspector": "fresnel.inspector",
    "runtime": "fresnel.runtime",
    "graph": "fresnel.graph",
    "nodes": "fresnel.nodes",
    "lib": "fresnel.lib",
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'fresnel' has no attribute {name!r}")
    module = importlib.import_module(target)
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted([*_LAZY, "__version__", "compile_graph", "load_graph"])


def load_graph(path: str) -> Any:
    """Load a graph document. Convenience wrapper."""
    from fresnel.graph.schema import Graph

    return Graph.load(path)


def compile_graph(path_or_graph: Any, **kwargs: Any) -> str:
    """Compile a graph (or a path to one) to a Python script."""
    from fresnel.graph.compile import compile_graph as _compile
    from fresnel.graph.schema import Graph

    graph = (
        path_or_graph
        if isinstance(path_or_graph, Graph)
        else Graph.load(str(path_or_graph))
    )
    return _compile(graph, **kwargs)


if TYPE_CHECKING:
    from fresnel import (
        data,
        graph,
        inspector,
        interp,
        lib,
        logging,
        models,
        nodes,
        rewards,
        runtime,
        train,
    )

    __all__ = [
        "data",
        "graph",
        "inspector",
        "interp",
        "lib",
        "logging",
        "models",
        "nodes",
        "rewards",
        "runtime",
        "train",
    ]

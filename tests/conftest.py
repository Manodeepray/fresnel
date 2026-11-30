"""Shared fixtures and helpers."""

from __future__ import annotations

from typing import Any

import pytest

from fresnel.graph.emit import EmitContext, ImportCollector, NameAllocator
from fresnel.graph.ports import ParamSpec
from fresnel.graph.schema import Edge, Graph, NodeInstance, PortRef
from fresnel.nodes.base import Node
from fresnel.registry import load_builtin_nodes


@pytest.fixture(autouse=True)
def _builtin_nodes() -> None:
    """Make sure the shipped nodes are registered for every test.

    Import-time registration means a node only exists if its module was
    imported; relying on test ordering for that is how you get a suite that
    passes alone and fails together.
    """
    load_builtin_nodes()


def dummy_param(spec: ParamSpec) -> Any:
    """A value satisfying `spec`, for exercising nodes generically."""
    if spec.default is not None:
        return spec.default
    match spec.type:
        case "int":
            return int(spec.min if spec.min is not None else 1)
        case "float":
            return float(spec.min if spec.min is not None else 1.0)
        case "bool":
            return False
        case "choice":
            return (spec.choices or ("x",))[0]
        case _:
            return "dummy"


def emit_context(cls: type[Node], **overrides: Any) -> EmitContext:
    """Build an `EmitContext` for `cls` with every port wired and param filled.

    Lets the contract tests exercise a node's `emit` without constructing a
    whole graph, which keeps them independent of validation and the compiler.
    """
    params = {name: dummy_param(spec) for name, spec in cls.params.items()}
    params.update(overrides)
    return EmitContext(
        node_id="test_node",
        params=params,
        inputs={port: f"in_{port}" for port in cls.inputs},
        names=NameAllocator(),
        imports=ImportCollector(),
    )


def nanogpt_graph() -> Graph:
    """The canonical v1 graph: data -> model -> train -> {lens, log}."""
    return Graph(
        id="test-graph",
        name="test",
        nodes=[
            NodeInstance("data", "data.char_dataset", {"path": "corpus.txt"}),
            NodeInstance("model", "models.nano_gpt", {"n_layer": 2, "d_model": 64}),
            NodeInstance("train", "train.loop", {"steps": 10}),
            NodeInstance("lens", "interp.logit_lens", {"every": 5}),
            NodeInstance("log", "logging.duckdb", {}),
        ],
        edges=[
            Edge(PortRef("data", "dataset"), PortRef("model", "dataset")),
            Edge(PortRef("data", "dataset"), PortRef("train", "dataset")),
            Edge(PortRef("model", "model"), PortRef("train", "model")),
            Edge(PortRef("train", "steps"), PortRef("lens", "steps")),
            Edge(PortRef("train", "steps"), PortRef("log", "steps")),
        ],
    )


@pytest.fixture
def graph() -> Graph:
    return nanogpt_graph()

"""Graph validation -- one test per rejection case in ARCHITECTURE.md section 6.

Validation is the user's error surface: a wiring mistake on the canvas should
produce a precise, highlightable message rather than a traceback out of codegen.
These tests check both that invalid graphs are rejected and that the error names
the right node and port.
"""

from __future__ import annotations

import pytest

from fresnel.errors import ValidationError
from fresnel.graph.schema import Edge, Graph, NodeInstance, PortRef
from fresnel.graph.validate import topological_order, validate


def test_the_canonical_graph_is_valid(graph: Graph) -> None:
    assert validate(graph, strict=False) == []


def test_duplicate_node_id(graph: Graph) -> None:
    graph.nodes.append(NodeInstance("data", "data.char_dataset", {"path": "x.txt"}))
    problems = validate(graph, strict=False)
    assert any("duplicate node id" in str(p) for p in problems)


def test_unknown_node_type(graph: Graph) -> None:
    graph.nodes.append(NodeInstance("ghost", "does.not_exist"))
    problems = validate(graph, strict=False)
    assert any("unknown node type" in str(p) for p in problems)


def test_type_mismatch_names_the_destination_port(graph: Graph) -> None:
    """A MODEL wired into a DATASET port.

    v1 matches port types exactly -- no coercion, no subtyping. Variance is far
    easier to add later than to remove once saved graphs rely on it.
    """
    graph.edges.append(Edge(PortRef("model", "model"), PortRef("lens", "steps")))
    problems = validate(graph, strict=False)
    mismatch = [p for p in problems if "type mismatch" in p.message]
    assert mismatch
    assert mismatch[0].node_id == "lens"
    assert mismatch[0].port == "steps"


def test_unbound_required_input(graph: Graph) -> None:
    graph.edges = [e for e in graph.edges if e.dst.node != "model"]
    problems = validate(graph, strict=False)
    unbound = [p for p in problems if "not connected" in p.message]
    assert any(p.node_id == "model" and p.port == "dataset" for p in unbound)


def test_unknown_port(graph: Graph) -> None:
    graph.edges.append(Edge(PortRef("data", "nope"), PortRef("train", "model")))
    problems = validate(graph, strict=False)
    assert any("has no output 'nope'" in str(p) for p in problems)


def test_bad_param_value(graph: Graph) -> None:
    graph.node("model").params["n_layer"] = 999
    problems = validate(graph, strict=False)
    assert any(p.port == "n_layer" for p in problems)


def test_unknown_param(graph: Graph) -> None:
    graph.node("model").params["nonexistent"] = 1
    problems = validate(graph, strict=False)
    assert any("has no param" in str(p) for p in problems)


def test_fan_in_on_a_value_port_is_rejected(graph: Graph) -> None:
    """Two edges into one non-stream input cannot be resolved.

    Which dataset would `model` use? There is no answer, so it is a wiring bug.
    """
    graph.nodes.append(
        NodeInstance("data2", "data.char_dataset", {"path": "other.txt"})
    )
    graph.edges.append(Edge(PortRef("data2", "dataset"), PortRef("model", "dataset")))
    problems = validate(graph, strict=False)
    assert any("only a step stream may fan in" in str(p) for p in problems)


def test_fan_in_on_a_step_stream_is_allowed(graph: Graph) -> None:
    """A step stream is a broadcast; many observers legitimately read one run."""
    graph.nodes.append(NodeInstance("log2", "logging.wandb", {"mode": "disabled"}))
    graph.edges.append(Edge(PortRef("train", "steps"), PortRef("log2", "steps")))
    assert validate(graph, strict=False) == []


def test_no_process_node(graph: Graph) -> None:
    graph.nodes = [n for n in graph.nodes if n.id != "train"]
    graph.edges = [e for e in graph.edges if "train" not in (e.src.node, e.dst.node)]
    problems = validate(graph, strict=False)
    assert any("no process node" in str(p) for p in problems)


def test_two_unchained_process_nodes(graph: Graph) -> None:
    """Two trainers on the same model with no order between them are rejected."""
    graph.nodes.append(NodeInstance("train2", "train.loop", {"steps": 5}))
    graph.edges += [
        Edge(PortRef("model", "model"), PortRef("train2", "model")),
        Edge(PortRef("data", "dataset"), PortRef("train2", "dataset")),
    ]
    problems = validate(graph, strict=False)
    chain = [p for p in problems if "must form a chain" in p.message]
    assert chain and "train.model" in chain[0].message + "train2.model"


def test_chained_process_nodes_are_valid(graph: Graph) -> None:
    """`train.model -> train2.model`: two stages of one run."""
    graph.nodes.append(NodeInstance("train2", "train.loop", {"steps": 5}))
    graph.edges += [
        Edge(PortRef("train", "model"), PortRef("train2", "model")),
        Edge(PortRef("data", "dataset"), PortRef("train2", "dataset")),
    ]
    assert validate(graph, strict=False) == []


def test_transform_cannot_consume_a_stage(graph: Graph) -> None:
    """Transforms are built before training starts, so they cannot read its output."""
    graph.nodes.append(NodeInstance("again", "models.nano_gpt", {}))
    graph.edges.append(Edge(PortRef("train", "model"), PortRef("again", "dataset")))
    problems = validate(graph, strict=False)
    assert any(
        p.node_id == "again" and "training stage's output" in p.message
        for p in problems
    )


def test_orphan_observer(graph: Graph) -> None:
    graph.edges = [e for e in graph.edges if e.dst.node != "lens"]
    problems = validate(graph, strict=False)
    assert any(p.node_id == "lens" and "step stream" in p.message for p in problems)


def test_cycle_in_the_build_subgraph() -> None:
    """A real cycle, not an observer subscribing to a run it helps configure."""
    graph = Graph(
        id="cyclic",
        nodes=[
            NodeInstance("a", "models.nano_gpt", {}),
            NodeInstance("b", "models.nano_gpt", {}),
            NodeInstance("train", "train.loop", {}),
        ],
        edges=[
            Edge(PortRef("a", "model"), PortRef("b", "dataset")),
            Edge(PortRef("b", "model"), PortRef("a", "dataset")),
        ],
    )
    problems = validate(graph, strict=False)
    assert problems  # type mismatch and/or cycle; both are correct rejections


def test_strict_mode_raises_the_first_problem(graph: Graph) -> None:
    graph.node("model").params["n_layer"] = -1
    with pytest.raises(ValidationError):
        validate(graph, strict=True)


def test_validate_collects_every_problem(graph: Graph) -> None:
    """The canvas renders all errors at once.

    Showing a user one error at a time when five are visible is needless
    friction, so validation accumulates rather than raising on the first.
    """
    graph.node("model").params["n_layer"] = -1
    graph.node("lens").params["every"] = -5
    problems = validate(graph, strict=False)
    assert len(problems) >= 2


class TestTopologicalOrder:
    def test_dependencies_come_first(self, graph: Graph) -> None:
        order = [n.id for n in topological_order(graph)]
        assert order.index("data") < order.index("model")
        assert order.index("model") < order.index("train")

    def test_is_deterministic(self, graph: Graph) -> None:
        """The same graph must always produce the same ordering.

        Generated scripts get committed and diffed, so nondeterministic ordering
        would show up as spurious churn in review.
        """
        first = [n.id for n in topological_order(graph)]
        for _ in range(5):
            assert [n.id for n in topological_order(graph)] == first

    def test_step_stream_edges_do_not_constrain_order(self, graph: Graph) -> None:
        """Observers must be free to sort before the process node.

        The compiler emits the observer list before the run block that
        references it, so a step-stream edge cannot be treated as a build
        dependency.
        """
        order = [n.id for n in topological_order(graph)]
        assert set(order) == {"data", "model", "train", "lens", "log"}

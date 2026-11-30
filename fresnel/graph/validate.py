"""Graph validation.

Runs twice with the same code path: live on every canvas edit (so wiring
mistakes surface as you make them) and again before compiling (so codegen can
assume a well-formed graph and never defend against one).

Errors carry `node_id` and `port` so the canvas can highlight the offending
element. `validate` collects every problem rather than raising on the first --
showing a user one error at a time when five are visible is needless friction.
"""

from __future__ import annotations

import itertools

from fresnel.errors import ParamError, RegistryError, ValidationError
from fresnel.graph.ports import PortType
from fresnel.graph.schema import Graph, NodeInstance
from fresnel.nodes.base import Node, NodeKind
from fresnel.registry import get_node, load_builtin_nodes


def validate(graph: Graph, *, strict: bool = True) -> list[ValidationError]:
    """Return every problem found. Raises the first one if `strict`.

    `strict=False` is for the canvas, which wants the whole list to render.
    `strict=True` is for `compile_graph`, which wants to stop.
    """
    load_builtin_nodes()
    problems: list[ValidationError] = []

    problems += _check_ids(graph)
    classes = _resolve_types(graph, problems)
    problems += _check_params(graph, classes)
    problems += _check_edges(graph, classes)
    problems += _check_required_inputs(graph, classes)
    problems += _check_process_nodes(graph, classes)
    problems += _check_observers(graph, classes)
    problems += _check_acyclic(graph, classes)

    if strict and problems:
        raise problems[0]
    return problems


# -- individual checks --------------------------------------------------------


def _check_ids(graph: Graph) -> list[ValidationError]:
    seen: set[str] = set()
    out: list[ValidationError] = []
    for node in graph.nodes:
        if node.id in seen:
            out.append(ValidationError("duplicate node id", node_id=node.id))
        seen.add(node.id)
    return out


def _resolve_types(
    graph: Graph, problems: list[ValidationError]
) -> dict[str, type[Node]]:
    """Map node id -> node class, recording unknown types as problems."""
    classes: dict[str, type[Node]] = {}
    for node in graph.nodes:
        try:
            classes[node.id] = get_node(node.type)
        except RegistryError as exc:
            problems.append(ValidationError(str(exc), node_id=node.id))
    return classes


def _check_params(
    graph: Graph, classes: dict[str, type[Node]]
) -> list[ValidationError]:
    out: list[ValidationError] = []
    for node in graph.nodes:
        cls = classes.get(node.id)
        if cls is None:
            continue

        for name in node.params:
            if name not in cls.params:
                out.append(
                    ValidationError(
                        f"{node.type} has no param {name!r}", node_id=node.id, port=name
                    )
                )

        for name, spec in cls.params.items():
            try:
                spec.resolve(node.params.get(name))
            except ParamError as exc:
                out.append(
                    ValidationError(
                        f"param {name!r}: {exc}", node_id=node.id, port=name
                    )
                )
    return out


def _check_edges(graph: Graph, classes: dict[str, type[Node]]) -> list[ValidationError]:
    out: list[ValidationError] = []
    fan_in: dict[tuple[str, str], int] = {}

    for edge in graph.edges:
        src_cls = classes.get(edge.src.node)
        dst_cls = classes.get(edge.dst.node)

        if not graph.has_node(edge.src.node):
            out.append(ValidationError(f"edge from unknown node {edge.src.node!r}"))
            continue
        if not graph.has_node(edge.dst.node):
            out.append(ValidationError(f"edge to unknown node {edge.dst.node!r}"))
            continue
        if src_cls is None or dst_cls is None:
            continue

        src_spec = src_cls.outputs.get(edge.src.port)
        dst_spec = dst_cls.inputs.get(edge.dst.port)

        if src_spec is None:
            out.append(
                ValidationError(
                    f"{src_cls.type} has no output {edge.src.port!r}",
                    node_id=edge.src.node,
                    port=edge.src.port,
                )
            )
            continue
        if dst_spec is None:
            out.append(
                ValidationError(
                    f"{dst_cls.type} has no input {edge.dst.port!r}",
                    node_id=edge.dst.node,
                    port=edge.dst.port,
                )
            )
            continue

        # Exact match only. No coercion and no subtyping in v1: variance is far
        # easier to add later than to take away once graphs depend on it.
        if src_spec.type is not dst_spec.type:
            out.append(
                ValidationError(
                    f"type mismatch: {edge.src} is {src_spec.type}, "
                    f"{edge.dst} expects {dst_spec.type}",
                    node_id=edge.dst.node,
                    port=edge.dst.port,
                )
            )

        key = (edge.dst.node, edge.dst.port)
        fan_in[key] = fan_in.get(key, 0) + 1

    for (node_id, port), count in fan_in.items():
        dst_cls = classes.get(node_id)
        if dst_cls is None or count < 2:
            continue
        spec = dst_cls.inputs.get(port)
        # A step stream is a broadcast: many observers legitimately read one
        # run. Every other port is a single value and cannot be fed twice.
        if spec is not None and spec.type is not PortType.STEP_STREAM:
            out.append(
                ValidationError(
                    f"{count} edges feed one input; only a step stream may fan in",
                    node_id=node_id,
                    port=port,
                )
            )
    return out


def _check_required_inputs(
    graph: Graph, classes: dict[str, type[Node]]
) -> list[ValidationError]:
    out: list[ValidationError] = []
    for node in graph.nodes:
        cls = classes.get(node.id)
        if cls is None:
            continue
        bound = set(graph.inputs_of(node.id))
        for name, spec in cls.inputs.items():
            if spec.required and name not in bound:
                out.append(
                    ValidationError(
                        f"required input {name!r} is not connected",
                        node_id=node.id,
                        port=name,
                    )
                )
    return out


def _check_process_nodes(
    graph: Graph, classes: dict[str, type[Node]]
) -> list[ValidationError]:
    """One process node, or several that form a chain of training stages.

    Stages run one after another, each training the model the previous one
    produced, so each must depend on the one before it (normally
    `sft.model -> grpo.model`). Two unrelated trainers in one graph would train
    the same model object in some arbitrary order, which is never what was meant.
    Nothing but another stage may consume a stage's output yet, because the
    compiler builds every transform before the first stage starts.
    """
    process = [n for n in graph.nodes if _kind(classes, n) is NodeKind.PROCESS]
    if not process:
        return [ValidationError("graph has no process node -- nothing would run")]
    out: list[ValidationError] = []
    ancestors = _data_ancestors(graph, classes)
    process_ids = {n.id for n in process}
    for node in graph.nodes:
        if (
            _kind(classes, node) is NodeKind.TRANSFORM
            and ancestors[node.id] & process_ids
        ):
            out.append(
                ValidationError(
                    "a transform cannot take a training stage's output yet "
                    "(only another training stage can)",
                    node_id=node.id,
                )
            )
    if len(process) == 1:
        return out
    for node in process:
        cls = classes.get(node.id)
        if cls is not None and getattr(cls, "stage_arg", None) is None:
            out.append(
                ValidationError(
                    f"{node.type} cannot run as one stage of several",
                    node_id=node.id,
                )
            )
    ordered = sorted(process, key=lambda n: len(ancestors[n.id] & process_ids))
    for before, after in itertools.pairwise(ordered):
        if before.id not in ancestors[after.id]:
            out.append(
                ValidationError(
                    f"training stages must form a chain: wire {before.id}.model "
                    f"into {after.id}.model (or remove one)",
                    node_id=after.id,
                )
            )
    return out


def _data_ancestors(
    graph: Graph, classes: dict[str, type[Node]]
) -> dict[str, set[str]]:
    """Every node each node depends on, ignoring step-stream subscriptions."""
    parents: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    for edge in graph.edges:
        src_cls = classes.get(edge.src.node)
        spec = src_cls.outputs.get(edge.src.port) if src_cls else None
        if spec is not None and spec.type is PortType.STEP_STREAM:
            continue
        if edge.dst.node in parents and edge.src.node in parents:
            parents[edge.dst.node].add(edge.src.node)
    memo: dict[str, set[str]] = {}

    def walk(nid: str, seen: frozenset[str] = frozenset()) -> set[str]:
        if nid in memo:
            return memo[nid]
        acc: set[str] = set()
        for p in parents[nid]:
            if p in seen:  # cycle; reported by _check_acyclic
                continue
            acc |= {p} | walk(p, seen | {nid})
        memo[nid] = acc
        return acc

    return {nid: walk(nid) for nid in parents}


def _check_observers(
    graph: Graph, classes: dict[str, type[Node]]
) -> list[ValidationError]:
    out: list[ValidationError] = []
    for node in graph.nodes:
        cls = classes.get(node.id)
        if cls is None or cls.kind is not NodeKind.OBSERVER:
            continue
        stream_port = getattr(cls, "stream_input", "steps")
        feeds = graph.inputs_of(node.id)
        if stream_port not in feeds:
            out.append(
                ValidationError(
                    "observer is not connected to a step stream",
                    node_id=node.id,
                    port=stream_port,
                )
            )
    return out


def _check_acyclic(
    graph: Graph, classes: dict[str, type[Node]]
) -> list[ValidationError]:
    """Detect cycles in the build subgraph.

    Step-stream edges are excluded: they are a subscription, not a data
    dependency, so an observer reading a run it also configures is not a cycle.
    """
    adjacency: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    for edge in graph.edges:
        src_cls = classes.get(edge.src.node)
        if src_cls is None:
            continue
        spec = src_cls.outputs.get(edge.src.port)
        if spec is None or spec.type is PortType.STEP_STREAM:
            continue
        if edge.dst.node in adjacency:
            adjacency[edge.src.node].add(edge.dst.node)

    # Kahn's algorithm. If nodes remain once no in-degree-zero node is left,
    # whatever remains is a cycle.
    in_degree = {node_id: 0 for node_id in adjacency}
    for dsts in adjacency.values():
        for dst in dsts:
            in_degree[dst] += 1

    queue = [n for n, d in in_degree.items() if d == 0]
    visited = 0
    while queue:
        current = queue.pop()
        visited += 1
        for nxt in adjacency[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if visited != len(adjacency):
        stuck = sorted(n for n, d in in_degree.items() if d > 0)
        return [
            ValidationError(
                f"graph contains a cycle through {stuck}",
                node_id=stuck[0] if stuck else None,
            )
        ]
    return []


def _kind(classes: dict[str, type[Node]], node: NodeInstance) -> NodeKind | None:
    cls = classes.get(node.id)
    return cls.kind if cls else None


def topological_order(graph: Graph) -> list[NodeInstance]:
    """Build-phase ordering: every node after the nodes it depends on.

    Assumes a validated graph. Step-stream edges are excluded for the same
    reason as in `_check_acyclic`, which also means observers sort freely --
    they are ordered later by the compiler, by graph position.
    """
    load_builtin_nodes()
    classes = {n.id: get_node(n.type) for n in graph.nodes}

    dependencies: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    for edge in graph.edges:
        spec = classes[edge.src.node].outputs.get(edge.src.port)
        if spec is None or spec.type is PortType.STEP_STREAM:
            continue
        dependencies[edge.dst.node].add(edge.src.node)

    # Deterministic output matters: the generated script is committed and
    # diffed, so the same graph must always produce byte-identical code.
    order: list[str] = []
    remaining = dict(dependencies)
    while remaining:
        ready = sorted(n for n, deps in remaining.items() if not deps - set(order))
        if not ready:
            raise ValidationError(f"cycle among {sorted(remaining)}")
        for node_id in ready:
            order.append(node_id)
            del remaining[node_id]

    by_id = {n.id: n for n in graph.nodes}
    return [by_id[node_id] for node_id in order]

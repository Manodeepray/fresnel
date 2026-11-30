"""Contract tests, parameterized over the whole registry.

These are the highest-leverage tests in FRESNEL, because they are the only ones
that scale automatically: every node anyone ever adds is checked by them the
moment it is registered, with no new test written.

The important one is `test_emit_calls_declared_target`. The thin-wrapper rule
from `ARCHITECTURE.md` section 1 -- a node declares the library symbol it calls
and does nothing else -- would otherwise be a convention enforced by code review
and eroded by the first person in a hurry. Because each node names its `target`
in data, the rule becomes mechanically checkable: parse the emitted code, find
the call, compare it to the declaration.

That turns "please keep nodes thin" into a failing test.
"""

from __future__ import annotations

import ast
import importlib

import pytest

from fresnel.graph.ports import ParamSpec, PortSpec, PortType
from fresnel.nodes.base import Node, NodeKind, ObserverNode, ProcessNode
from fresnel.registry import all_nodes, load_builtin_nodes
from fresnel.runtime.events import Capture
from tests.conftest import emit_context

load_builtin_nodes()
NODE_CLASSES = sorted(all_nodes().values(), key=lambda c: c.type)
NODE_IDS = [c.type for c in NODE_CLASSES]


def dotted_name(node: ast.AST) -> str | None:
    """Render `a.b.c` from an AST attribute/name chain."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


@pytest.mark.parametrize("cls", NODE_CLASSES, ids=NODE_IDS)
class TestEveryNode:
    def test_declaration_is_valid(self, cls: type[Node]) -> None:
        cls.check_declaration()

    def test_type_is_dotted_and_unique(self, cls: type[Node]) -> None:
        assert "." in cls.type
        assert all_nodes()[cls.type] is cls

    def test_target_resolves_to_a_real_symbol(self, cls: type[Node]) -> None:
        """The declared target must actually exist.

        Not checked at registration time: resolving it imports the library, and
        therefore torch, which would make building the canvas palette in a web
        process impossible. So it is checked here instead.
        """
        module_path, _, symbol = cls.target.rpartition(".")
        module = importlib.import_module(module_path)
        assert hasattr(module, symbol), f"{cls.target} does not exist"

    def test_emit_calls_declared_target(self, cls: type[Node]) -> None:
        """The emitted code must call exactly the declared `target`.

        This is the enforcement of the thin-wrapper principle.
        """
        emission = cls.emit(emit_context(cls))
        tree = ast.parse(emission.code.strip())

        called = {
            dotted_name(n.func)
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and dotted_name(n.func)
        }
        assert cls.target in called, (
            f"{cls.__name__}.emit() calls {called or '{}'} "
            f"but declares target={cls.target!r}"
        )

    def test_emitted_code_is_valid_python(self, cls: type[Node]) -> None:
        ast.parse(emit_context(cls) and cls.emit(emit_context(cls)).code.strip())

    def test_port_types_are_valid(self, cls: type[Node]) -> None:
        for spec in (*cls.inputs.values(), *cls.outputs.values()):
            assert isinstance(spec, PortSpec)
            assert isinstance(spec.type, PortType)

    def test_params_are_resolvable(self, cls: type[Node]) -> None:
        """Every param either has a valid default or is explicitly required.

        A param that is neither would make a graph uncompilable in a way the
        canvas could not explain to the user.
        """
        for name, spec in cls.params.items():
            assert isinstance(spec, ParamSpec)
            if not spec.required:
                spec.check(spec.default)
            else:
                assert spec.default is None, f"{name} is required but has a default"

    def test_descriptor_is_json_serializable(self, cls: type[Node]) -> None:
        import json

        payload = cls.descriptor().to_dict()
        json.loads(json.dumps(payload))
        assert payload["type"] == cls.type
        assert payload["kind"] in {str(k) for k in NodeKind}

    def test_captures_are_declared_properly(self, cls: type[Node]) -> None:
        requires = getattr(cls, "requires", frozenset())
        assert all(isinstance(c, Capture) for c in requires)
        if not issubclass(cls, ObserverNode):
            assert not requires, "only observers consume captures"

    def test_kind_matches_base_class(self, cls: type[Node]) -> None:
        if issubclass(cls, ProcessNode):
            assert cls.kind is NodeKind.PROCESS
        elif issubclass(cls, ObserverNode):
            assert cls.kind is NodeKind.OBSERVER
        else:
            assert cls.kind is NodeKind.TRANSFORM


class TestRegistryShape:
    def test_every_process_node_is_a_trainer_on_the_shared_loop(self) -> None:
        # Phase 4 added SFT/DPO/GRPO. They must all go through fresnel.train so
        # they share control, checkpointing and observers -- no private loops.
        process = [c for c in NODE_CLASSES if c.kind is NodeKind.PROCESS]
        assert process
        for cls in process:
            assert cls.target.startswith("fresnel.train."), cls.type

    def test_every_observer_has_a_step_stream_input(self) -> None:
        for cls in NODE_CLASSES:
            if cls.kind is not NodeKind.OBSERVER:
                continue
            port = cls.inputs[cls.stream_input]  # type: ignore[attr-defined]
            assert port.type is PortType.STEP_STREAM

    def test_palette_groups_by_category(self) -> None:
        from fresnel.registry import palette

        groups = palette()
        assert groups
        flat = [n for nodes in groups.values() for n in nodes]
        assert len(flat) == len(NODE_CLASSES)

    def test_importing_nodes_does_not_import_torch(self) -> None:
        """Node declarations must stay import-light.

        The API process builds the palette and has no torch installed. A node
        module that imports torch at module scope would break that, and the
        failure would show up as a 500 from the web server rather than anywhere
        near the node that caused it.

        Run in a subprocess because torch may already be loaded in this one.
        """
        import subprocess
        import sys

        code = (
            "import sys; from fresnel.registry import palette; palette();"
            "print('torch' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "False", "building the palette imported torch"


def test_every_node_target_resolves_through_the_package_facade() -> None:
    """Generated scripts do `import fresnel` then `fresnel.<mod>.<fn>`; the lazy
    façade must expose every module a node targets (regression: fresnel.rewards)."""
    import fresnel

    for cls in all_nodes().values():
        mod, _, fn = cls.target.rpartition(".")
        sub = mod.split(".", 1)[1]
        obj = getattr(fresnel, sub.split(".")[0])
        for part in sub.split(".")[1:]:
            obj = getattr(obj, part)
        assert callable(getattr(obj, fn)), cls.target

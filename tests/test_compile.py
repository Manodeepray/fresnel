"""Codegen.

Because codegen is the only execution path, these tests carry more weight than
they would in a system where the graph could also be interpreted. The generated
script is what runs, what tracebacks point at, and what a user reads after
pressing Eject -- so "is it valid Python" is the floor, and "is it readable" is
the actual requirement.
"""

from __future__ import annotations

import ast

import pytest

from fresnel.graph.compile import compile_detailed, compile_graph
from fresnel.graph.schema import Graph

TIMESTAMP = "2026-10-29T00:00:00+00:00"


@pytest.fixture
def source(graph: Graph) -> str:
    return compile_graph(graph, timestamp=TIMESTAMP)


class TestGeneratedScript:
    def test_is_valid_python(self, source: str) -> None:
        ast.parse(source)

    def test_is_deterministic(self, graph: Graph) -> None:
        a = compile_graph(graph, timestamp=TIMESTAMP)
        b = compile_graph(graph, timestamp=TIMESTAMP)
        assert a == b

    def test_matches_the_documented_shape(self, source: str) -> None:
        """The target output in ARCHITECTURE.md section 8.

        Pinned deliberately. If this breaks, either the doc or the compiler is
        wrong, and that is a conversation worth being forced into rather than a
        drift to be discovered months later.
        """
        assert "import fresnel" in source
        assert "dataset = fresnel.data.char_dataset(" in source
        assert "model = fresnel.models.nano_gpt(" in source
        assert "observers = [" in source
        assert "fresnel.interp.LogitLens(" in source
        assert "run = fresnel.train.loop(" in source
        assert source.rstrip().endswith("run.start()")

    def test_header_names_the_graph(self, source: str) -> None:
        assert "test-graph" in source
        assert TIMESTAMP in source

    def test_build_order_precedes_use(self, source: str) -> None:
        assert source.index("dataset = ") < source.index("model = ")
        assert source.index("model = ") < source.index("run = ")

    def test_observers_are_passed_to_the_loop(self, source: str) -> None:
        assert "observers=observers" in source

    def test_control_channel_is_wired_by_default(self, source: str) -> None:
        assert "control=fresnel.runtime.ControlFile(" in source

    def test_control_can_be_omitted(self, graph: Graph) -> None:
        """An ejected script someone wants to run bare needs no control file."""
        source = compile_graph(graph, control=False, timestamp=TIMESTAMP)
        assert "ControlFile" not in source
        ast.parse(source)

    def test_params_left_at_default_none_are_omitted(self, graph: Graph) -> None:
        """Only knobs that were actually turned should appear.

        `fresnel.logging.WandBLogger(entity=None, run_name=None)` is noise in a
        file a human reads.
        """
        graph.nodes.append(
            __import__("fresnel.graph.schema", fromlist=["NodeInstance"]).NodeInstance(
                "wb", "logging.wandb", {"mode": "disabled"}
            )
        )
        from fresnel.graph.schema import Edge, PortRef

        graph.edges.append(Edge(PortRef("train", "steps"), PortRef("wb", "steps")))
        source = compile_graph(graph, timestamp=TIMESTAMP)
        assert "entity=None" not in source
        assert "run_name=None" not in source

    def test_every_referenced_fresnel_symbol_exists(self, source: str) -> None:
        """Catches compiler/library drift without running training.

        If a node's target is renamed in the library but not in its declaration,
        the generated script still parses -- it just fails at import time, six
        hours into someone's evening. This finds it in milliseconds.
        """
        import importlib

        tree = ast.parse(source)
        dotted: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            parts: list[str] = []
            func = node.func
            while isinstance(func, ast.Attribute):
                parts.append(func.attr)
                func = func.value
            if isinstance(func, ast.Name) and func.id == "fresnel":
                dotted.add("fresnel." + ".".join(reversed(parts)))

        assert dotted, "no fresnel calls found in generated source"
        for path in dotted:
            module_path, _, symbol = path.rpartition(".")
            module = importlib.import_module(module_path)
            assert hasattr(module, symbol), f"{path} does not exist"


class TestCompileDetailed:
    def test_reports_the_process_node(self, graph: Graph) -> None:
        result = compile_detailed(graph, timestamp=TIMESTAMP)
        assert result.process_node_id == "train"
        assert result.graph_id == "test-graph"

    def test_reports_observers(self, graph: Graph) -> None:
        result = compile_detailed(graph, timestamp=TIMESTAMP)
        assert len(result.observer_vars) == 2


class TestNaming:
    def test_the_run_variable_is_called_run(self, source: str) -> None:
        """Not `run_2`, and not `steps`.

        `run.start()` reads better than `steps.start()`, which is why
        `ProcessNode` sets `var_hint`.
        """
        assert "run = fresnel.train.loop(" in source
        assert "run_2" not in source

    def test_duplicate_node_types_get_distinct_variables(self) -> None:
        from fresnel.graph.schema import Edge, NodeInstance, PortRef

        graph = Graph(
            id="two-datasets",
            nodes=[
                NodeInstance("d1", "data.char_dataset", {"path": "a.txt"}),
                NodeInstance("d2", "data.char_dataset", {"path": "b.txt"}),
                NodeInstance("m", "models.nano_gpt", {}),
                NodeInstance("t", "train.loop", {"steps": 1}),
            ],
            edges=[
                Edge(PortRef("d1", "dataset"), PortRef("m", "dataset")),
                Edge(PortRef("d1", "dataset"), PortRef("t", "dataset")),
                Edge(PortRef("m", "model"), PortRef("t", "model")),
            ],
        )
        source = compile_graph(graph, timestamp=TIMESTAMP)
        assert "dataset = " in source
        assert "dataset_2 = " in source
        ast.parse(source)


class TestExampleGraph:
    def test_the_shipped_example_compiles(self) -> None:
        graph = Graph.load("examples/graphs/nanogpt_logit_lens.json")
        source = compile_graph(graph, timestamp=TIMESTAMP)
        ast.parse(source)
        assert "tinyshakespeare" in source

    def test_round_trips_through_json(self) -> None:
        original = Graph.load("examples/graphs/nanogpt_logit_lens.json")
        restored = Graph.from_json(original.to_json())
        assert compile_graph(restored, timestamp=TIMESTAMP) == compile_graph(
            original, timestamp=TIMESTAMP
        )

    def test_node_position_does_not_affect_compilation(self) -> None:
        """Dragging a node must not change what the experiment does."""
        original = Graph.load("examples/graphs/nanogpt_logit_lens.json")
        moved = Graph.load("examples/graphs/nanogpt_logit_lens.json")
        for node in moved.nodes:
            object.__setattr__(node, "pos", (node.pos[0] + 500, node.pos[1] - 300))
        assert compile_graph(moved, timestamp=TIMESTAMP) == compile_graph(
            original, timestamp=TIMESTAMP
        )


class TestPipeline:
    """Several chained trainers compile to one `Pipeline` with ordered stages."""

    @pytest.fixture
    def pipeline_source(self) -> str:
        graph = Graph.load("examples/graphs/arith_pipeline.json")
        return compile_graph(graph, timestamp=TIMESTAMP)

    def test_is_valid_python(self, pipeline_source: str) -> None:
        ast.parse(pipeline_source)

    def test_one_pipeline_one_control_channel(self, pipeline_source: str) -> None:
        assert pipeline_source.count("fresnel.train.Pipeline(") == 1
        assert pipeline_source.count("fresnel.runtime.ControlFile(") == 1
        assert '["sft", "grpo", "dpo"]' in pipeline_source
        # Step counts, so the UI knows the whole run's length from step 1.
        assert "steps=[600, 150, 150]" in pipeline_source

    def test_stages_run_in_chain_order(self, pipeline_source: str) -> None:
        order = [
            pipeline_source.index(s)
            for s in ("sft.start()", "grpo.start()", "dpo.start()")
        ]
        assert order == sorted(order)

    def test_each_stage_trains_the_previous_stages_model(
        self, pipeline_source: str
    ) -> None:
        grpo = pipeline_source[pipeline_source.index("grpo = ") :]
        assert grpo.split("(", 1)[1].lstrip().startswith("sft.model,")
        dpo = pipeline_source[pipeline_source.index("dpo = ") :]
        assert dpo.split("(", 1)[1].lstrip().startswith("grpo.model,")
        assert 'stage=pipeline.stage("dpo")' in pipeline_source

    def test_single_trainer_graphs_are_unchanged(self, source: str) -> None:
        assert "Pipeline" not in source and "stage=" not in source

# Nodes, the registry, and codegen (`fresnel/graph`, `fresnel/nodes`, `fresnel/registry.py`)

## What it is

The contract between the canvas and the library. A **node** declares "I call
this library function, with these typed ports and these params." A **graph**
is JSON of placed nodes and edges. **Codegen** turns a graph into a readable
Python script, and that script is the only thing that ever runs.

## Why

- Nodes stay thin, so the library stays usable on its own and generated
  scripts read like hand-written ones.
- Codegen as the only execution path means a UI run and a script run cannot
  differ. "Eject" is free: it shows the file that ran.
- A decorator registry makes "add a node" a contained contribution.
- This layer imports **no torch**, so the API and CLI start fast.

## How it works

### Ports and params (`fresnel/graph/ports.py`)

- `PortType` (`:27`): `dataset`, `tokenizer`, `model`, `optimizer`,
  `step_stream`, `metric_series`, `checkpoint`, `activations`, `artifact`,
  `reward`. An edge is valid only between equal types.
- `PortSpec` (`:50`): type, required, doc. One edge per input port; GRPO's
  several rewards are separate ports (`reward`, `reward_2`, `reward_3`).
- `ParamSpec` (`:91`): `int|float|str|bool|choice|path|device`, default,
  min/max, choices, doc. `check()` (`:144`) validates a value; the canvas renders
  widgets from it. A `device` value must match `DEVICE_PATTERN` (`:87`); the
  canvas shows the server's real devices for it ([device.md](device.md)).

### Nodes (`fresnel/nodes/base.py`)

- `Node` (`:50`) class attributes: `type` (e.g. `"train.sft"`), `label`,
  `category`, `target` (dotted façade path, e.g. `"fresnel.train.sft"`), `doc`,
  `inputs`, `outputs`, `params`, `positional`, `var_hint`.
- `check_declaration()` (`:88`) runs at registration and rejects malformed nodes.
- `emit(ctx)` (`:137`) / `build_call` (`:160`) produce the call expression.
- Kinds: `TransformNode` (`:205`), `ProcessNode` (`:215`, the trainer: its
  emission collects observers and calls `.start()`), `ObserverNode` (`:266`,
  emitted into the `observers = [...]` list).
- `descriptor()` (`:190`) → JSON for the palette (`fresnel nodes --json`, `GET /nodes`).

Built-in nodes: `fresnel/nodes/{data,models,train,rewards,interp,logging}.py`.

### Registry (`fresnel/registry.py`)

`@register_node` (`:46`) checks the declaration and adds it by `type`.
`load_builtin_nodes()` (`:108`) imports the node modules. `palette()` (`:90`)
groups descriptors by category. Tests call `load_builtin_nodes` in an autouse
fixture (`tests/conftest.py`).

### Graph schema (`fresnel/graph/schema.py`)

`Graph` (`:130`): `id`, `name`, `nodes: [NodeInstance]`, `edges: [Edge]`,
`fresnel_version`. `NodeInstance` (`:73`): `id`, `type`, `params`, `pos`,
`title`. `Edge` (`:50`): `source: [node, port]` → `target: [node, port]`.
`Graph.load/save` round-trip JSON. Example graphs: `examples/graphs/*.json`.

### Validation (`fresnel/graph/validate.py:21`)

Returns a list of problems (never raises): unknown node types, unknown ports,
type mismatches, missing required inputs, bad params, cycles, and process
nodes that do not form a chain (`_check_process_nodes`, `:194`, with
`_data_ancestors`, `:248`). `topological_order` orders nodes for emission.

### Codegen (`fresnel/graph/compile.py`, `emit.py`)

`compile_graph` (`compile.py:79`): validate → topological order → each node
emits into an `EmitContext` (`emit.py:110`), which hands out readable variable
names (`NameAllocator`, `:28`), collects imports (`ImportCollector`, `:54`),
and renders literals. Output shape (pinned by `tests/test_compile.py`):

```python
import fresnel
dataset = fresnel.data.arithmetic(n_digits=2, block_size=32, seed=0)
model = fresnel.models.nano_gpt(dataset=dataset, n_layer=2, ...)
observers = [fresnel.interp.LogitLens(every=25, ...), fresnel.logging.DuckDBLogger(...)]
run = fresnel.train.sft(model, dataset, steps=600, ..., observers=observers,
                        control=fresnel.runtime.ControlFile())
run.start()
```

### Multi-stage graphs (added 2026-11-30, ARCHITECTURE §14.11)

Several trainers in one graph are allowed when they form a chain:
`sft.model → grpo.model → dpo.model`. Each trainer has a `model` output port.
`ProcessNode.output_attrs` (`base.py:245`) makes that port the *attribute*
`sft.model` instead of the run object, and `ProcessNode.stage_arg` (`:238`) is
the keyword a stage is passed as. `_emit_pipeline` (`compile.py:337`) emits:

```python
pipeline = fresnel.train.Pipeline(["sft", "grpo", "dpo"], control=fresnel.runtime.ControlFile())
sft = fresnel.train.sft(model, dataset, ..., observers=observers, stage=pipeline.stage("sft"))
sft.start()
grpo = fresnel.train.grpo(sft.model, dataset, reward=correct, ..., stage=pipeline.stage("grpo"))
grpo.start()
```

Stage variables are named after the trainer (`stage_name`, `:332`). Observers
wired to any stage's `steps` watch **every** stage; there is one observers list.
The rules validation enforces:

- **Unchained trainers are rejected.** They would train the same model in an
  arbitrary order.
- **A transform may not read a stage's output.** Every transform is built
  before the first stage starts.

A graph with one trainer compiles exactly as before. The example is
`examples/graphs/arith_pipeline.json`.

## How to rebuild it

1. `PortType` + `PortSpec` + `ParamSpec`.
2. `Node` with class attributes and `check_declaration`; a dict registry.
3. `Graph` JSON round-trip; then validation rules one at a time, each with a test.
4. Emit: one line per TransformNode in topological order, observers into a
   list, the ProcessNode last. Snapshot-test the output.

## How to extend it

**Add a node**: in the right `fresnel/nodes/*.py`, subclass the right kind,
set `type`/`target`/ports/params, decorate with `@register_node`. The target
must resolve through the façade (`tests/test_contract.py` checks this). No UI
change is needed: the palette and param widgets come from the descriptor.

**Add a port type**: add to `PortType` and give it a colour in
`ui/src/components/FresnelNode.tsx`. That is a contract change, so note it in
ARCHITECTURE.md.

## Your notes


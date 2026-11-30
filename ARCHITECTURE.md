# FRESNEL — Architecture

**Status:** binding contract for v1. Short by design.
**Rule:** this document defines *shape* — interfaces, types, schemas, protocols.
It deliberately contains **no function bodies**. Those are the user's to write.

---

## 0. What we're building

A node-graph IDE for training and interpretability experiments. You wire a graph
on a canvas, press Run, watch it live, pause it, inspect it, resume it — and at
any point eject a plain Python script that does exactly the same thing.

---

## 1. The load-bearing principle

> **Nodes are thin metadata wrappers over real library functions.**

Each node declares: *the library symbol I call*, *my input ports*, *my output
ports*, *my scalar params*. It does not implement behavior.

This single rule buys three properties:

1. **Generated code is readable** — it's a sequence of ordinary library calls.
2. **The library works without the UI** — `import fresnel` is a complete product.
3. **Contributing is cheap** — a new interp method is one library function plus
   one small declaration. This is the `transformers`-style expandability goal.

Violate it (put logic in a node) and all three break at once. Every design
decision below exists to protect this rule.

---

## 2. Layers

```
┌─ ui/          React 19 + React Flow canvas, live viz panels
├─ api/         FastAPI: graph CRUD, run launch, event stream over WS
├─ fresnel/
│    graph/     schema · validate · compile (graph → Python)
│    nodes/     thin declarations ─── the only thing the canvas knows about
│    runtime/   event bus · control channel · storage
│    lib/       REAL IMPLEMENTATIONS ─── what nodes wrap, what codegen calls
└─ reference/   background specs. not a backlog.
```

Dependency direction is strictly downward. `lib/` imports nothing from
`nodes/`, `graph/`, or above. That's what keeps the library standalone.

---

## 3. Execution model

**Codegen is the only execution path.**

```
canvas ──> graph.json ──> compile ──> run_<id>.py ──> subprocess
                                          │              │
                                       "Eject"        events ──> DuckDB ──> UI
                                      shows this      control <── file <── UI
```

Pressing **Run** compiles the graph to a script and launches it with
`subprocess.Popen(start_new_session=True)`. There is no second interpreter, no
executor that walks the graph at runtime.

**Why this matters:** a UI run and a script run cannot diverge, because they are
the same run. It eliminates an entire class of "works in the notebook, breaks in
the dashboard" bugs, and makes headless the default rather than a supported
mode. The run survives the UI closing because it was never the UI's child.

**Cost, accepted:** stack traces point at generated code, so the generated script
must be genuinely readable and must be kept on disk next to the run.

---

## 4. Port and param types

Two distinct concepts, and conflating them is the most common node-graph design
mistake:

- **Ports** are edges between nodes. They carry objects. They render as sockets.
- **Params** are scalars configured on the node. They render in an inspector
  panel and are **baked as literals into the generated code.**

### `fresnel/graph/ports.py`

```python
class PortType(StrEnum):
    DATASET       = "dataset"        # iterable of samples + vocab metadata
    TOKENIZER     = "tokenizer"
    MODEL         = "model"          # nn.Module + metadata
    OPTIMIZER     = "optimizer"
    STEP_STREAM   = "step_stream"    # live stream from a ProcessNode
    METRIC_SERIES = "metric_series"  # named time series
    CHECKPOINT    = "checkpoint"     # path + metadata
    ACTIVATIONS   = "activations"
    ARTIFACT      = "artifact"       # file/dir produced by a node

@dataclass(frozen=True)
class PortSpec:
    type: PortType
    required: bool = True
    doc: str = ""

@dataclass(frozen=True)
class ParamSpec:
    type: Literal["int", "float", "str", "bool", "choice", "path"]
    default: Any = None
    choices: tuple[str, ...] | None = None
    min: float | None = None
    max: float | None = None
    doc: str = ""
```

Connection rule for v1: **exact type match only.** No coercion, no subtyping.
Add variance later if it's actually needed; it's much harder to remove.

---

## 5. Node contract

### `fresnel/nodes/base.py`

```python
class Node(ABC):
    type:     ClassVar[str]                        # "interp.logit_lens"
    label:    ClassVar[str]                        # "Logit Lens"
    category: ClassVar[str]                        # canvas palette group
    target:   ClassVar[str]                        # "fresnel.lib.logit_lens.LogitLens"
    inputs:   ClassVar[Mapping[str, PortSpec]]  = {}
    outputs:  ClassVar[Mapping[str, PortSpec]]  = {}
    params:   ClassVar[Mapping[str, ParamSpec]] = {}

    @classmethod
    def emit(cls, ctx: EmitContext) -> Emission: ...
```

`target` is the enforcement mechanism for §1: the node states, in data, which
library symbol it wraps. Codegen uses it, and a contract test asserts the
emitted code actually calls it. **A node whose `emit` calls something other than
its `target` is a bug.**

Because `target` + `inputs` + `params` fully determine the call for the common
case, the base class provides a **default `emit`**. Most nodes override nothing.

### Three node kinds

```python
class TransformNode(Node):
    """Build-phase. Runs once, returns objects. Dataset, model, optimizer,
    checkpoint loading, post-hoc analysis."""

class ProcessNode(Node):
    """Long-lived. Emits a STEP_STREAM, accepts control signals.
    Training is the canonical instance. Compiles to a loop, not a call."""
    emits_stream: ClassVar[str] = "steps"

class ObserverNode(Node):
    """Subscribes to a STEP_STREAM. Fires every N steps. Every interp tool
    and every logger is one of these."""
    requires: ClassVar[frozenset[Capture]] = frozenset()
```

### Capture declaration — the instrumentation foundation

```python
class Capture(StrEnum):
    LOSS        = "loss"          # always available, free
    LOGITS      = "logits"
    ACTIVATIONS = "activations"
    GRADIENTS   = "gradients"
    WEIGHTS     = "weights"
    OPTIMIZER   = "optimizer_state"
```

This is the most important performance decision in the system. An
`ObserverNode` declares what it needs; the training loop installs **only the
hooks some active observer asked for, and only on steps where that observer
actually fires.**

Consequences to preserve:

- A graph with no observers must have **zero** hook overhead.
- A logit-lens observer with `every=50` means hooks are active on 2% of steps.
- Hook installation is therefore dynamic per-step, not once at startup.

Get this wrong and FRESNEL becomes a tool people disable before real runs. This
is why "solid instrumentation foundation" was the right first slice.

### Observer interface

```python
class Observer(Protocol):
    every: int
    requires: frozenset[Capture]

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None: ...
    def on_run_end(self, ctx: RunContext) -> None: ...
```

`on_step` returns scalar metrics to merge into the step record, or `None`.
Heavy artifacts (a logit-lens grid, an attention matrix) are written by the
observer to storage directly, keyed by `(run_id, step)` — they do not travel
through the return value.

**Invariant:** an exception raised in `on_step` is caught, logged, and
swallowed. An analysis bug must never kill a training run. After N consecutive
failures the observer is disabled for the rest of the run and an alert is
emitted.

---

## 6. Graph schema

### `fresnel/graph/schema.py`

```json
{
  "fresnel_version": "0.1",
  "id": "01JD...",
  "name": "nanogpt + logit lens",
  "created_at": "2026-10-01T12:00:00Z",
  "nodes": [
    {
      "id": "n1",
      "type": "data.char_dataset",
      "params": { "path": "examples/data/tinyshakespeare.txt", "block_size": 128 },
      "pos": [120, 80]
    }
  ],
  "edges": [
    { "from": ["n1", "dataset"], "to": ["n3", "dataset"] }
  ]
}
```

`pos` is UI-only and must never affect compilation. Everything else is
semantic. The graph file **is** the experiment definition — versioned,
diffable, shareable.

### Validation (`validate.py`) — must reject

| | |
|---|---|
| Type mismatch | `MODEL` wired into a `DATASET` port |
| Cycles | in the transform subgraph |
| Unbound required port | required input with no incoming edge |
| Unknown node type | not in the registry |
| Bad param | wrong type, outside `min`/`max`, not in `choices` |
| Fan-in on a non-stream port | two edges into one input |
| Multiple `ProcessNode`s | Allowed only as a chain of stages, each depending on the previous (`a.model → b.model`); see §14 amendment 11 |
| Orphan observer | `ObserverNode` not connected to a `STEP_STREAM` |

Validation runs on every canvas edit (cheap, live feedback) and again before
compile. Errors carry `node_id` and `port` so the canvas can highlight them.

---

## 7. Registry

### `fresnel/registry.py`

```python
NODES: dict[str, type[Node]] = {}

def register_node(cls: type[Node]) -> type[Node]: ...   # decorator
def get_node(type_name: str) -> type[Node]: ...
def all_nodes() -> Mapping[str, type[Node]]: ...
def palette() -> Mapping[str, list[NodeDescriptor]]: ...  # category → nodes, for the UI
```

Registration validates the declaration at import time and fails loudly:
duplicate `type`, unresolvable `target`, port type not in `PortType`, param with
neither default nor `required`.

The API exposes `palette()` at `GET /nodes`, so **the canvas palette is
generated from the registry.** Adding a node makes it appear in the UI with no
frontend change. That is the whole expandability story, and it only works if
nodes stay declarative.

---

## 8. Codegen

### `fresnel/graph/compile.py`

```python
@dataclass
class EmitContext:
    node_id: str
    params:  dict[str, Any]
    inputs:  dict[str, str]           # port name → variable name in the script
    def var(self, hint: str) -> str: ...                    # fresh, readable name
    def require_import(self, module: str, symbol: str | None = None) -> str: ...

@dataclass
class Emission:
    code:    str                       # one or more statements
    outputs: dict[str, str]            # output port name → bound variable name

def compile_graph(g: Graph) -> str: ...
```

Pipeline:

1. `validate(g)` — hard fail on any error
2. Topologically sort the transform subgraph
3. Emit **build phase** — one statement per `TransformNode`, in topo order
4. Collect observers — every `ObserverNode` consuming the `ProcessNode`'s stream
5. Emit **observer list**
6. Emit **run block** from the `ProcessNode`
7. Assemble: header · deduped sorted imports · build · observers · run
8. Format with `ruff format`

### Target output shape — this is the spec

```python
#!/usr/bin/env python3
# Generated by FRESNEL from graph 01JD... ("nanogpt + logit lens")
# at 2026-10-01T12:00:00Z. This is an ordinary script; edit and run it freely.

import fresnel

dataset = fresnel.data.char_dataset(
    path="examples/data/tinyshakespeare.txt",
    block_size=128,
)
model = fresnel.models.nano_gpt(
    n_layer=4,
    d_model=128,
    vocab_size=dataset.vocab_size,
)

observers = [
    fresnel.interp.LogitLens(every=50, layers="all", top_k=5),
    fresnel.logging.DuckDBLogger(db="runs.duckdb"),
    fresnel.logging.WandBLogger(project="fresnel"),
]

run = fresnel.train.loop(
    model,
    dataset,
    steps=2000,
    lr=3e-4,
    batch_size=32,
    observers=observers,
    control=fresnel.runtime.ControlFile(),
)
run.start()
```

Readability bar: **a researcher who has never opened the canvas should be able
to read, understand, and modify this.** If generated code stops meeting that
bar, the node declarations are carrying too much logic — fix the nodes, not the
generator.

**Round-trip is one-way in v1.** Graph → Python only. Compiling stores a hash of
the generated file; if the file on disk has changed, the UI warns rather than
silently overwriting. Python → graph parsing is an open question (§12).

---

## 9. Runtime

### Step events — `fresnel/runtime/events.py`

```python
@dataclass(frozen=True)
class StepEvent:
    run_id:    str
    step:      int
    wall_time: float
    loss:      float | None
    metrics:   Mapping[str, float]

@dataclass
class StepContext:
    """Passed to Observer.on_step. Exposes only what the observer declared."""
    event:       StepEvent
    model:       nn.Module
    batch:       Any
    captures:    Mapping[Capture, Any]   # populated per `requires`
    storage:     Storage
```

### Control channel — `fresnel/runtime/control.py`

Zero-infrastructure by design: a polled file, not a message broker.

```
.fresnel/runs/<run_id>/
    graph.json          the graph this run came from
    run.py              the generated script (what "Eject" shows)
    control.json        written by API/UI, polled by the loop
    status.json         written by the loop, read by API/UI
    checkpoints/
    stdout.log
```

```python
class ControlCommand(StrEnum):
    PAUSE_SAFE  = "pause_safe"    # finish step, checkpoint, then halt
    PAUSE_FORCE = "pause_force"   # halt now, checkpoint immediately
    RESUME      = "resume"
    STOP        = "stop"          # checkpoint, exit cleanly
    CHECKPOINT  = "checkpoint"    # checkpoint, keep running
```

The loop polls `control.json` **at step boundaries only** — never mid-backward.
That is what makes pause safe and checkpoints consistent.

**Invariant:** every control command that changes run state writes a checkpoint
*before* acting. Pause included. A paused run must be fully usable for
evaluation and intervention.

A paused run keeps its process alive and blocks on the poll loop. Pause is not
a stop; the model stays resident on the GPU so resuming is instant and so the
paused checkpoint can be inspected without a reload.

### Storage — `fresnel/runtime/storage.py`

DuckDB, single file, no server. Reuse the existing schema in
`storage/logger.py` (`metric_points`, `alerts`, `step_summaries`); add a `runs`
table keyed by `run_id` holding graph id, status, and timestamps.

Heavy artifacts (logit-lens grids, attention matrices) go to
`.fresnel/runs/<run_id>/artifacts/` as `.npy`, with a row in DuckDB pointing at
the path. Do not put large tensors in DuckDB.

---

## 10. v1 node set — exactly six

| Node type | Kind | Wraps | Ports |
|---|---|---|---|
| `data.char_dataset` | Transform | `lib.data.CharDataset` | → `dataset` |
| `models.nano_gpt` | Transform | `lib.models.NanoGPT` | `dataset?` → `model` |
| `train.loop` | **Process** | `lib.train.TrainLoop` | `model`, `dataset` → `steps` |
| `interp.logit_lens` | Observer | `lib.logit_lens.LogitLens` | `steps` → `metric_series` |
| `logging.duckdb` | Observer | `lib.logging.DuckDBLogger` | `steps` → — |
| `logging.wandb` | Observer | `lib.logging.WandBLogger` | `steps` → — |

Six nodes, one working graph, end to end, with pause/resume and eject. Ship that
before adding a seventh.

`tracker.py` and the six existing modules in `modules/` are **raw material** for
`lib/`, not the design — their hook logic is reusable, their "attach a tracker
object to a script" shape is not.

---

## 11. Test strategy

Tests are executable spec. Claude writes these; reading them is the fastest way
to internalize the contract.

**Contract tests — parameterized over the whole registry.** These are the
highest-value tests in the project because they scale automatically to every
future node:

- `target` resolves to a real importable symbol
- `emit()` produces code whose AST contains a call to `target`
- all port types are valid `PortType` members
- every param has a `default` or is explicitly required
- `type` is unique and dotted; `category` is non-empty

**Graph validation** — one test per rejection case in §6.

**Codegen golden tests** — fixture graph → snapshot script. Diffs in generated
output become visible review material rather than silent drift.

**Generated-code smoke test** — compile the v1 graph, `ast.parse` it, assert
every referenced `fresnel.*` symbol exists. Catches codegen/library drift
without running training.

**Overhead test** — N steps with zero observers vs. a bare loop; assert wall
clock within a few percent. This is the test that protects §5's capture design.

**Capture test** — an observer requiring nothing installs zero hooks; an
observer with `every=50` has hooks active on exactly 2% of steps.

**Silence test** — an observer that raises is swallowed, the run completes, an
alert is recorded, and the observer is disabled after N failures.

---

## 12. Open questions

Unresolved. Do not let these block v1; do let them stop us from painting into a
corner.

1. **Comparison / branching** (pillar 2). How do two runs from one graph get
   represented — a param sweep node, N graph instances, or a run-level matrix
   outside the graph? Leaning: outside the graph. A sweep is not a dataflow
   concept.
2. **Python → graph round-trip.** Full bidirectionality is expensive and
   probably not worth it. Likely answer: never parse arbitrary Python; instead
   keep a FRESNEL block comment carrying the graph id, and treat an edited
   script as having left the canvas.
3. **Multi-GPU / DDP.** A param on `train.loop`, a wrapper node, or a run-level
   launch config? Leaning: launch config — it's a property of *how* you run, not
   *what* you run.
4. **Model sourcing.** One `models.hf_model` node with a repo-id param, or
   separate local/download nodes? Affects the palette's shape.
5. **Live artifact streaming.** Logit-lens grids via WS for liveness, or
   written to disk and polled by the UI? Polling is simpler and probably enough
   at `every=50`.
6. **Interventions on a paused run.** A second graph executed against the paused
   checkpoint, or imperative actions from the UI? This is where pillars 1 and 4
   meet and it is the least-designed area.

---

## 13. Build order

1. `ports.py`, `registry.py`, `nodes/base.py` — the contract
2. Contract tests — they'll fail until there are nodes, which is the point
3. `graph/schema.py`, `graph/validate.py`
4. `graph/compile.py` + golden tests
5. `lib/` + the six v1 nodes
6. `runtime/` — events, control, storage
7. `api/` — graph CRUD, run launch, WS event stream
8. `ui/` — React Flow canvas driven by `GET /nodes`

Steps 1–4 contain no ML code at all. That is intentional: the hard, most
load-bearing part of this system is the contract, and it can be built and fully
tested without a GPU.

---

## 14. Amendments — 2026-11-30 (overnight build)

These changed or extended the contract above. Each one is additive: no existing
graph or node breaks. Details are in `docs/`.

1. **Node set grew beyond six (§10).** It now includes `train.sft`, `train.dpo`,
   `train.grpo` (+ `train.loop`), `models.from_checkpoint`, `rewards.*`, and
   `data.arithmetic`. Run `fresnel nodes` for the full list.
2. **New port type `reward` (§4).** Reward nodes are TransformNodes that output
   `reward`. GRPO takes up to three (`reward`, `reward_2`, `reward_3`) and sums them, weighted.
3. **Objective protocol** (`fresnel/lib/objectives.py`). `TrainLoop` owns the
   loop, checkpointing, control, and observers. An objective supplies
   `bind` / `step` / `describe` → `ObjectiveOutput` (loss, metrics, samples).
   SFT, DPO, and GRPO are objectives, so the §9 runtime invariants hold for every trainer by construction.
4. *(Superseded by 11 for in-graph pipelines; cross-graph chaining still works.)*
   **Still one ProcessNode per graph** (§6 validation), but several process
   node *types* exist. Pipelines (SFT → GRPO) are separate graphs chained by
   `models.from_checkpoint` with `run:<id>[/<tag>]` or `run:latest-<trainer>`
   refs. Resolution lives in `fresnel/runtime/control.py` (`resolve_run_ref`,
   `latest_run`), which is torch-free.
5. **Checkpoint format**: `{"step", "model", "optimizer", "config", "model_class", "model_config", "vocab", "run_id", ...}`, enough to rebuild the model with no graph, at
   `runs/<id>/checkpoints/{step<N>,paused,final}.pt`.
6. **Storage connections are short-lived (§9).** DuckDB allows one process per
   file. The trainer opens per flush and retries on lock, so the API can read
   live. A persistent connection is opt-in (`hold=True`).
7. **API additions**: `/inspector/*` (views 1–5 over checkpoints),
   `/compare/*` (Runs tab), `/runs/{id}/dataset|samples` (Training tab). The
   `GraphStore` also serves `examples/graphs/` read-only.
8. **Inspector library** (`fresnel/lib/inspector/`, façade `fresnel.inspector`):
   a model adapter + `Cache`. Views are functions returning JSON-ready dicts.
9. **New param kind `device` (§3)**, flagged as a contract change. Values are
   `inherit|auto|cpu|mps|cuda[:N]`, validated by regex in `ParamSpec.check`.
   Trainers and datasets default to `inherit` (train where the model is; data
   stays on CPU). Model nodes default to `cpu`. Torch-side semantics are in
   `fresnel/lib/devices.py`; the available devices come from
   `GET /api/system/devices`. See `docs/device.md`.
10. **Serving (§9).** `fresnel serve` puts the API under `/api` and the built UI
   at `/` on one port. It binds to loopback by default; any other host requires a
   token. The metrics DB now lives at `<FRESNEL_HOME>/runs.duckdb` (relative DB
   paths resolve against the home). CORS allows only the Vite dev origin. See
   `docs/remote.md`.
11. **Multi-stage training in one graph** (2026-11-30, user-approved; supersedes
   the one-ProcessNode rule of 4 and §6). Trainers have a `model` output (the
   trained model, emitted as the attribute `<stage>.model` via the new
   `ProcessNode.output_attrs`). Validation accepts several process nodes when
   each depends on the one before it; it rejects unchained trainers and any
   transform that reads a stage's output. Compile emits one
   `fresnel.train.Pipeline([...], control=...)`, then each stage as
   `<name> = fresnel.train.<t>(prev.model, ..., stage=pipeline.stage("<name>"))`
   / `<name>.start()` (new `ProcessNode.stage_arg`). Stages share one run, one
   control channel, one continuous step axis, one observer lifetime (observers
   wired to *any* stage watch all of them), and one status file carrying
   `stage`, `stage_step`/`stage_steps` and `stages[]`. The compiler passes
   `steps=[...]` so the run's total is known from step 1. Each stage keeps its
   own optimizer and schedule.
   Checkpoints are `<stage>_step<N>.pt` / `<stage>_final.pt`, plus run-level
   `final.pt` after the last stage. `run:latest-<trainer>` resolves to
   `<trainer>_final.pt` when the run has one. Single-trainer graphs compile
   exactly as before. See `docs/nodes-and-codegen.md` and `docs/objectives.md`.
12. **Agent surface (Phases 6–7 v0)**, flagged as a contract change. New
   package `fresnel/agent/` (tools, loop, providers) and router `api/agent.py`.
   Tools are a `@tool` registry with a risk level (`read` | `edit` | `act`);
   each wraps a public FRESNEL function (`GraphStore`, `compile_graph`,
   `launch`, `ControlFile`, `Storage`), so there is no agent-only back door.
   Autonomy `suggest | ask | auto` gates them; `act` always asks in v0.
   Sessions are JSON at `<FRESNEL_HOME>/agent/<id>.json`. Providers are any
   OpenAI-compatible chat API (OpenRouter, OpenAI, Azure OpenAI, custom URL),
   configured in `.env`; keys never leave the server. `GraphStore` moved from
   `api/store.py` to `fresnel/runtime/graphstore.py`. New extra `agent`
   (httpx, python-dotenv). See `docs/agent.md`.
13. **Plugins, and the agent harness** (2026-12-01), flagged as a contract change.
   - **Plugins.** A plugin is a module `<FRESNEL_HOME>/plugins/fresnel_plugins/<name>.py`
     holding library functions, `@register_node` declarations whose `target` is
     `fresnel_plugins.<name>.<fn>`, and optional `inspect_<what>(adapter, **kw) -> dict`
     functions. `registry.load_plugins(dir)` imports them (a broken plugin is recorded
     in `plugin_errors()`, never fatal) and is remembered by `load_builtin_nodes()`.
     The API, CLI and `launch.prepare` enable the home's plugins, and `launch` puts the
     plugin dir on the run's `PYTHONPATH`, so compiled scripts `import fresnel_plugins.<name>`
     like any other target. `runtime/plugins.install` is the only way in: it imports the
     module and runs its pytest **in a separate process from a staging copy**, checks
     every node's target resolves inside the plugin, and installs only on a pass.
     `register_node` accepts re-registration of the same qualified class (a reload).
   - **Harness.** `runtime/checkpoints.py` (listing + cached loading, moved out of
     `api/inspector.py`), `runtime/evaluation.py` (`evaluate_checkpoint`: rebuilds the
     run's data node by calling its declared target with its saved params; one factory
     call, not a graph interpreter), `lib/evaluate.py`, `runtime/datasets.py`
     (URL / `hf:` download to `<home>/datasets/`, 50 MB cap). Agent: skills (markdown
     playbooks, built-in + `<home>/skills/`), profiles (role + tool subset + skills;
     `general`, `inspect`, `planner`), and tools for all of the above. Downloads and
     plugin installs are `act` (always ask). See `docs/plugins.md`, `docs/agent.md`.
14. **Weight-space programming** (2026-12-01), flagged as a contract change.
   An edit is a **program** (`def edit(ctx)`), written by the agent or a person,
   not a fixed method. `runtime/wsp.run_program` runs it out of process
   (`python -m fresnel.runtime.wsp_worker`) on a copy of the base, under a
   forward-pass budget enforced by forward pre-hooks and a wall-clock timeout,
   with training-split examples only. The parent recovers ΔW by diffing state
   dicts and scores base vs edited on the held-out split. Each attempt is a run
   dir `<home>/runs/wsp-<hex8>/` (`status.json` `kind: wsp_edit`,
   `checkpoints/edited.pt` in the base's checkpoint format, a synthetic
   `graph.json` naming the base so lineage works, `wsp/{program.py, job.json,
   result.json, edit.json, delta.pt}`), loadable as `run:wsp-<hex8>/edited`.
   Primitives live in `fresnel.wsp` (façade over `lib/wsp.py`). API: `/wsp/*`.
   The `wsp.*` canvas nodes are deferred. See `docs/weight-space.md`.

# FRESNEL — Roadmap

Four phases. Each one ends with something that **works**, not something that's
designed. Don't start a phase before the previous one runs.

Contract: `ARCHITECTURE.md`. Current tasks: `TODO.md`.

---

## Phase 0 — The contract

No ML code. No GPU. This is the part that's hard to change later, so it goes first.

- Repo restructure, package scaffolding, tooling (ruff / pytest / mypy)
- `ports.py` — port and param types
- `registry.py` — `@register_node`
- `nodes/base.py` — `Node`, the three node kinds, `Capture`
- `graph/schema.py` + `validate.py`
- `graph/compile.py` — graph → Python

**Done when:** a hand-written `graph.json` compiles to a readable script, and
the contract tests pass. The script doesn't have to *run* yet.

---

## Phase 1 — Make it run

- `fresnel/lib/` — real implementations (port the hook logic out of the old `tracker.py`)
- The six v1 nodes (`ARCHITECTURE.md` §10)
- `runtime/` — step events, control file, DuckDB storage
- Pause → checkpoint → resume, working from the CLI

**Done when:** the compiled script trains nanoGPT, logs to DuckDB, writes logit-lens
artifacts, and you can pause and resume it from another terminal.

---

## Phase 2 — The canvas

- FastAPI: graph CRUD, run launch, WS event stream
- React Flow canvas, palette generated from `GET /nodes`
- Live loss chart + logit-lens grid
- Pause / resume / stop buttons, and **Eject**

**Done when:** you build the nanoGPT graph by dragging, press Run, watch it
live, pause it, and eject the script.

---

## Phase 3 — Make it someone else's tool

- W&B node
- `README` with a 30-second demo GIF
- `pip install fresnel` works
- A "write your own node" guide — the expandability claim, proven in a doc
- Then: second interp tool, second model source, comparison view

---

## Parked (deliberately)

Kubernetes · prompt optimization · plugin marketplace · eval harness ·
red-teaming · resource manager · 3-tier UI · desktop shell · the spectral/ΔW
research. All of it is a *use case on top of* Phase 1–3, not a prerequisite.

---

# Learning track

Don't read all of this. Read what the current phase needs, when it needs it.

## Concepts — Phase 0

| Topic | Why you need it |
|---|---|
| Topological sort | Build-phase ordering in `compile.py`. Kahn's algorithm, ~20 lines. |
| Registry pattern | How `@register_node` works and why it beats a big `if/elif`. |
| `dataclass`: `frozen`, `ClassVar`, `field` | Every type in `ports.py`. Know why mutable class-level defaults bite. |
| `StrEnum` vs `Enum` | JSON serialization of `PortType`. |
| `typing.Protocol` | Structural typing for `Observer` — duck typing the type checker understands. |
| Python `ast` module | `ast.parse` + `ast.unparse`. Needed for the contract test that checks emitted code calls `target`. |
| pytest `parametrize` + fixtures | The registry-wide contract tests. |
| Pydantic vs dataclasses | When each is right. Rough answer: Pydantic at I/O boundaries, dataclasses internally. |

## Concepts — later phases

Phase 1: PyTorch forward/backward hooks (`register_forward_hook`,
`register_full_backward_hook`) · hook removal and leaks · `torch.save`
checkpoint format · DuckDB basics · atomic file writes.

Phase 2: FastAPI WebSockets · React Flow custom nodes and handles · Zustand ·
Canvas 2D for charts.

## Codebases to read — highest value thing on this page

Read **two of these properly** rather than six shallowly. Reading real code is
the fastest way to get better at this.

| Project | Read it for |
|---|---|
| **ComfyUI** | The closest existing analogue. Look at `NODE_CLASS_MAPPINGS` and `INPUT_TYPES` — that's their version of our registry + ports. Note what they got *wrong* too: no codegen, no eject, logic lives in nodes. |
| **`timm`** | `@register_model` — the simplest clean registry in ML. Start here, it's small. |
| **`transformers`** | How a huge library stays contributable. Auto classes, config objects, the "one model = one file" rule. |
| **Prefect** or **Dagster** | DAG + task decorator, run state machines, pause/resume semantics. We're solving their problem in a different domain. |
| **Langflow** | Node schema → auto-generated UI. Directly relevant to Phase 2. |
| **TransformerLens** | `HookPoint` and hook naming conventions. Phase 1. |

## Papers

Only the logit lens matters for v1. Everything else is later.

**For v1:**
1. nostalgebraist, *interpreting GPT: the logit lens* (2020) — the original blog post. Short.
2. Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) — the residual stream. Explains *why* the logit lens works at all.
3. Belrose et al., *Eliciting Latent Predictions with the Tuned Lens* (2023) — where naive logit lens is unreliable. Read this before trusting your own output.

**Later, for the research use case you parked:**
- Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence* (2024) — intruder dimensions
- Martin & Mahoney on heavy-tailed self-regularization — the α metric / WeightWatcher
- *The Curse of Depth in Large Language Models* (2025) — LayerNorm and dead deep layers

---

**One rule:** if you're reading or specifying for more than a day without code
running, you've drifted. That's how this project stalled twice.

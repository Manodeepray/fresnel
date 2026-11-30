# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## 1. Your Role (read this first)

**As of 2026-11-30, Claude builds FRESNEL with the user.** The user is learning to
code separately and no longer wants this project to double as a learning
exercise. The goal is a very good open-source tool. The old rule ("the user writes all
implementation code") is retired. So are the "reference implementation, then
rebuild it yourself from `phase0-start`" plan and the learning track in
`ROADMAP.md`, which is now optional background reading.

### How to work

- **Write the implementation:** library, runtime, API, and UI. Write tests
  alongside it. Keep `ARCHITECTURE.md`, `ROADMAP.md`, `TODO.md`, `updates.md` current.
- **Have opinions and push back.** If a request conflicts with the architecture
  or bloats scope, say so plainly and name the failure mode before building it.
  This project has stalled twice from spec bloat, so working code beats new specs.
- **The user decides product direction.** Claude decides implementation detail and
  flags anything that would change the contract in `ARCHITECTURE.md` before
  changing it.
- **Explain big changes briefly:** what changed, why, and what it affects. Don't
  narrate the obvious.

### Execution

- **Never run training.** No long training jobs and no GPU work. CPU-only smoke runs
  of a few steps are fine for verifying changes.
- Running tests, type-checks, linters, and builds to verify your own changes is
  expected. Ask before anything long-running, networked, or destructive.
- Commit only when the user asks.

---

## 1b. Docs-alongside-code Rule (added 2026-11-30, user request)

**Every module, subsystem, or tab Claude builds gets a matching doc in `docs/`,
written in the same session as the code.** The user reads these to understand,
recreate, and annotate each part. So:

- `docs/README.md` is the index. Each section gets a file, for example `docs/runtime.md`
  or `docs/inspector.md`.
- Each doc explains **what the part is, why it exists, how it works** (data flow,
  key types and functions with `path:line` pointers), **how to rebuild it from
  scratch** in steps, and **how to extend it**. It ends with a `## Your notes`
  section that Claude never edits.
- When code changes, update its doc in the same change. A stale doc is a bug.
- **Modularity:** keep each feature self-contained in its own module and node
  file, with one public entry point. New interp views, trainers, and tabs plug
  in through the registry or a tab list; they never edit unrelated code.
- **Device:** everything runs on CPU by default and takes a `device` setting
  (`"auto"` | `"cpu"` | `"cuda"`), so GPU works without code changes.

---

## 2. TODO Tracking Rule

**Maintain `TODO.md` at the project root as the canonical task tracker.**

- Active tasks only, not a changelog
- Checkbox list grouped by priority (`## High`, `## Medium`, `## Low`)
- Mark `[x]` when done; remove on the next cleanup pass
- Add a task when starting it; tick it when finishing
- Never beyond ~30 lines — archive completed items to `updates.md`
- Tasks should name **who** does them when it isn't obvious: `(user)` / `(claude)`

---

## 3. Session Updates Rule

**Every session, without exception:** append an entry to `updates.md` before the
session ends.

```
## Session: YYYY-MM-DD
### Context
### Files Read
### Files Created / Edited
### Key Decisions Made This Session
```

- Most recent session at the **top**, below the header
- Log every file read (name + why) and every file created/edited (name + what
  changed + why)
- Be specific. "Updated X" is not enough
- Note which files the **user** wrote vs. which you wrote
- Never skip, even for small changes
- If `updates.md` is missing, create it first

---

## 4. Project Overview

**FRESNEL** is a visual IDE for training and interpretability experiments — a
node-graph canvas (ComfyUI / n8n in spirit) for mechanistic interpretability and
live training runs.

**Thesis: accessibility.** Interp research today means gluing TransformerLens +
custom hooks + ad-hoc plotting together in a notebook. FRESNEL makes those
experiments something you can *see*, wire up, and run — while keeping an escape
hatch to plain Python so researchers trust it.

### Four pillars (v1 scope — deliberately narrow)

1. **Training run controller** — pause / resume / restart / end, checkpoint-safe
2. **Experiment orchestrator** — multiple runs, state, comparison
3. **One or two interp tools, done properly** — logit lens first. Not twenty.
4. **Drag-and-drop canvas** — experiment authoring *and* visualization

Cross-cutting: **W&B and external-tool integration**, and
**`transformers`-style expandability** — a registry so adding a new interp
method or optimizer is a contained contribution, not a fork.

### After v1 (see `ROADMAP.md` Phases 4–10)

Training covers the whole TRL toolbox (SFT, DPO, PPO, GRPO, RLVR, RLHF, …), with
datasets, rewards, generations, and losses all visualized, and W&B as first class.
Anyone can train, run interp, watch interp during training, and add their own tools,
either by hand, agent-assisted (in-app agent with sub-agents), or fully automated
(an MCP server, so Claude Code or any agent can drive FRESNEL). Every change is
git-tracked and shown live. **Rule: agents use the same surface as humans** —
graph JSON, compile → subprocess, the control file. No agent-only back door.
Then **weight-space programming** (Phase 9): agents edit weights directly with no
training, and the edit program is itself a node graph. **Swarms at scale** (Phase 10)
are **not in the current plan**. The user is researching them; don't plan or build them.

### Explicitly out of scope for v1

Kubernetes, prompt optimization, community plugin marketplace, a home-grown
benchmark zoo (benchmarks are Phase 4c, wrapping lm-evaluation-harness), red-teaming, resource manager, 3-tier UI, Electron/Tauri shell, the
remaining 16 specced modules. The spectral / ΔW / LoRA-intruder-dimension
research (`novlty-of-tracker.md`) is a **use case to build on the platform
later**, not the platform's purpose.

### Key documents

| File | Role |
|---|---|
| `ARCHITECTURE.md` | **Binding** design contract — node model, ports, graph schema, codegen. Read before writing any code. |
| `ROADMAP.md` | Phases 0–3 (v1) and 4–10 (post-v1: TRL training breadth + W&B, git-backed tracking, MCP server, in-app agent + sub-agents, accessibility, weight-space programming; swarms parked) |
| `TODO.md` | Active task tracker |
| `updates.md` | Session history |
| `modification.md` | Raw scope notes — original source of truth for intent |
| `reference/specs/` | The 20 v2 module specs. **Reference library, not a plan.** |
| `reference/` | `interp-analysis-tool.md`, `INTERP_TOOL_SPEC.md`, `gui.md`, `REQUIREMENTS_SPEC.md`, `novlty-of-tracker.md` — background reading |
| `design1.md`, `design2.md` | Aesthetic blueprints (still authoritative for visual design) |
| `mockui/` | Static HTML prototype — the visual target |

**Spec discipline:** this project has previously died of spec bloat (~340 KB of
specification against ~7 KB of working code). Specs are reference, not progress.
Do not write new module specs unless asked. Do not treat `reference/specs/` as a
backlog.

---

## 5. Architecture Decisions (stable — details in `ARCHITECTURE.md`)

### The load-bearing principle

**Nodes are thin metadata wrappers over real library functions.** The library is
the product; a node declares "I call this function, with these ports." Put logic
*inside* a node and two things break: generated code becomes unreadable, and the
library stops being usable without the UI.

### Decided

- **The graph compiles to readable Python.** Codegen is not a feature, it is the
  **only execution path** — "Run" compiles then launches the generated script as
  a subprocess. This makes UI runs and script runs identical by construction.
  "Eject" just reveals the file that already ran.
- **Training is a stateful streaming node** (`ProcessNode`), not a DAG step. It
  is long-lived, emits a step-event stream, and accepts control signals.
  Interp tools are `ObserverNode`s that subscribe to that stream.
- **Two node kinds in the contract from day one**: `TransformNode` (run →
  return) and `ProcessNode` (long-lived → stream + control).
- **Registry via decorator** (`@register_node`) — the expandability mechanism.
- **Zero-infrastructure default.** Training works with no Redis, no Postgres, no
  Docker. DuckDB for metrics; a polled control file for pause/resume. Redis and
  Postgres are optional upgrades.
- **Package name:** `fresnel` (was `proceduralinterp`).

### Invariants (non-negotiable)

- Every intervention — including pause — **checkpoints before executing**
- **Hook failures are silent by default.** An analysis bug must never crash training
- The library is fully usable **without the UI**; headless is the default, not a mode
- FRESNEL **orchestrates** TransformerLens / SAELens / Captum; it does not replace them
- 3–5 lines to instrument an existing training script
- Every metric carries a health color (white → green → yellow → orange → red)

### Visual design

- **Background** `#FAF9F5` warm off-white — never pure white, never dark by default
- **Borders** `#141413` deep charcoal, 1–4px
- **Accent** `#a2bffe` pastel blue — sparing; active states, gauges, highlights
- **Type** Lora (serif) for headers and reports; JetBrains Mono for data and code

### Stack

- **Frontend** React 19 + TypeScript + Vite · React Flow (node canvas) · Canvas
  2D for live charts (10 Hz; SVG too slow) · D3 for custom charts · Zustand ·
  Three.js deferred until the 3D cascade is actually needed
- **Backend** FastAPI + Uvicorn · PyTorch native hooks (forward + backward) ·
  DuckDB (metrics) · Postgres + Redis + Celery optional · Claude API as default
  LLM judge, pluggable · nnsight optional hook backend for remote/large models
- **Desktop** Pywebview recommended; Electron / Tauri supported

---

## 6. Commands

Python lives in `.venv`: `pip install -e ".[all,dev]"`, or equivalently
`pip install -r requirements.txt && pip install -e . --no-deps`. On a GPU box,
install the CUDA torch wheel first (`docs/install.md`). Extras: `train` (torch),
`storage` (duckdb), `api`, `wandb`, `hf` (transformers), `dev`. Python 3.11+
(developed on 3.12), Node 22. The core (`graph/`, `nodes/`, `registry`) has **no
runtime dependencies** on purpose. Don't add imports there that need extras.

```bash
pytest                                   # whole suite (-q, strict markers)
pytest tests/test_compile.py::test_name  # one test
pytest -m "not slow"                     # skip real-model / many-step tests
ruff check fresnel tests api && ruff format fresnel tests api
mypy                                     # strict; checks fresnel/ and tests/

fresnel nodes                            # node palette as the canvas sees it
fresnel validate|compile|run examples/graphs/nanogpt_logit_lens.json
fresnel runs | status | pause | resume | stop | logs -f | eject <run_id>

uvicorn api.main:app --reload --port 8000   # API
cd ui && npm run dev                         # Vite :5173, proxies /api -> :8000
cd ui && npm run build                       # tsc + vite build (the UI type-check)
fresnel serve [--host 0.0.0.0 --port 8000 --token T]  # API + built UI on one port (docs/remote.md)
fresnel run -f <graph.json>                  # launch and follow to the end
fresnel download dataset <url|hf:repo> <name> | download model <org/name>  # docs/downloads.md (HF_TOKEN in .env)
fresnel datasets | models                    # what is on disk
```

Runs land in `.fresnel/` (override with `--home` or `FRESNEL_HOME`).
`<home>/runs.duckdb` holds metrics.

## 7. Code map (the parts you need several files to see)

- **Layering is strictly downward:** `ui → api → fresnel/{graph,nodes,runtime} → fresnel/lib`.
  `lib/` imports nothing above it. `api/` is a thin shell: if an endpoint grows
  logic, that logic belongs in `fresnel/`.
- **Public façade vs. implementation.** The top-level `fresnel/{train,models,data,interp,logging}.py`
  modules only re-export from `fresnel/lib/`. Generated scripts and node
  declarations target the **façade** names. Keep those names stable.
- **Node → codegen path.** `nodes/*.py` declare nodes (ports from
  `graph/ports.py`, base classes in `nodes/base.py`) and register them with
  `@register_node`. Registration happens on import: `registry.load_builtin_nodes()`
  imports them, and `tests/conftest.py` calls it in an autouse fixture.
  `graph/schema.py` holds `Graph`/`NodeInstance`/`Edge`. `graph/validate.py`
  rejects bad graphs. `graph/compile.py` + `graph/emit.py` (`EmitContext`,
  `ImportCollector`, `NameAllocator`) turn a graph into a readable script. The
  target shape of that script is spec'd in `ARCHITECTURE.md` §8.
- **Run path.** `runtime/launch.py` compiles, writes the script into the run dir,
  then `Popen(start_new_session=True)`. The CLI (`fresnel/cli.py`) and
  `POST /runs` both go through it. There is no graph interpreter anywhere, so
  don't add one.
- **Runtime channels.** `runtime/control.py` handles control through a polled
  file (`ControlFile`, `RunDirs`, `ControlCommand`; pause = `PAUSE_SAFE`, which
  checkpoints first). `runtime/events.py` + `runtime/observer.py` handle the
  step-event stream and ObserverNode dispatch (hook errors are swallowed).
  `runtime/storage.py` writes to DuckDB. The API's WebSocket *polls* storage
  (`STREAM_INTERVAL`) instead of using a broker.
- **UI.** `ui/src/api/{client,types}.ts` mirrors the API's schemas. State lives
  in Zustand stores (`useGraphStore`, `useRunStore`). The canvas is React Flow
  (`Canvas.tsx`, `FresnelNode.tsx`), and the palette comes from `fresnel nodes --json`
  / the API.
- **Tests are spec.** `test_contract.py` checks every registered node against the
  contract generically. `test_compile.py` covers codegen output. `test_control.py`
  and `test_observer.py` cover the runtime invariants. `test_integration.py` runs
  end to end.

---

## 8. Current state & handoff (written 2026-11-30, end of the laptop sessions)

> The user moved development to a server and continues there in a new Claude
> session. This section holds everything the last session knew. **Once you have
> picked it up, shorten it.** Move what is still true into `TODO.md` or the
> docs, because a long stale section here is a bug. Detailed history:
> `updates.md` (newest at the top). Memory backup and restore steps:
> `claude-setup/`.

### 8.1 Where the code is

- **Branch `reference/phase0`.** The last commit is `d283fa5` ("Phase 1: …"). Everything after
  Phase 1 is in this working tree; the user decides when and where to commit
  (TODO: branch strategy, `reference/phase0` → `main`?). If you are reading
  this on the server, the user has already committed and pushed it.
- **Verified green at handoff:**
  - `pytest` (whole suite) on CPU.
  - `ruff check fresnel tests api`.
  - `mypy` (69 files).
  - `cd ui && npm run build`.
  - A live smoke: 12 CPU steps of `arith_sft` under `fresnel serve`, then the
    endpoints for metrics + alerts, meta PATCH, checkpoint listing, lens with
    `device=auto`, and DELETE.
- **Never tested on a GPU.** The device plumbing works by construction only.
  The first CUDA smoke run is the user's job, or needs their explicit OK.
  Training and GPU work stay off-limits to Claude (§1).

### 8.2 What exists (all written by Claude; the user wrote none of it)

- **Library** (`fresnel/lib/`, re-exported by `fresnel/{models,data,train,rewards,inspector,interp,logging}.py`):
  - NanoGPT (`models.py`).
  - Char dataset and an **arithmetic task** (`tasks.py`): `12+07=19`-style
    problems, the playground for every trainer.
  - Rewards (`rewards.py`).
  - `TrainLoop` (`train.py`) with pluggable **objectives** (`objectives.py`):
    SFT, DPO and GRPO. The recipe for adding Distill is in
    `docs/objectives.md`.
  - Devices (`devices.py`).
  - Logit lens.
  - Inspector library (`lib/inspector/`):
    - `lens.py`: logit and tuned lens.
    - `attention.py`: head patterns plus automatic labels (previous-token, sink, induction).
    - `patching.py`: activation patching.
    - `directions.py`: difference-of-means probe, locate, export `.pt`.
    - `weights.py`: norms, stable rank, spectrum, Hill α, ΔW between checkpoints.
    - `model.py`: loading.
- **Nodes** (`fresnel nodes`):
  - Data: `data.arithmetic`, `data.char_dataset`.
  - Models: `models.nano_gpt`, `models.from_checkpoint`.
  - Trainers: `train.sft`, `train.dpo`, `train.grpo`.
  - Rewards: `rewards.*` (exact_match, brevity, …).
  - Observers: `interp.logit_lens`, `logging.duckdb`, `logging.wandb`.
- **Runtime** (`fresnel/runtime/`):
  - `launch.py`: compile → `run.py` → detached Popen.
  - `control.py`: the control file (pause = checkpoint first), plus
    `resolve_run_ref` for `run:<id>/<tag>` and `run:latest-<trainer>`.
  - `observer.py` and `events.py`.
  - `storage.py`: DuckDB with **short-lived connections**, because DuckDB
    allows one process per file.
  - `health.py`: alert rules.
  - `meta.py`: tags, notes, archive and delete.
  - `compare.py`: Runs table, param diff, lineage.
- **API** (`api/`): `main.py` (graphs, runs, control, metrics, artifacts, WS),
  `training.py`, `inspector.py`, `runs.py`, `system.py` (`/system/devices`),
  `serve.py` (`fresnel serve`, token gate, built UI under `/`, API under `/api`),
  and `agent.py` (agent sessions/models). The graph JSON store is now
  `fresnel/runtime/graphstore.py`. Every endpoint is listed in `docs/api.md`.
- **UI** (`ui/src/`). Tabs are registered in `tabs/registry.ts`:
  - **Canvas:** React Flow, palette with search, undo/redo, param panel with
    `DeviceSelect`, run panel, run controls, eject.
  - **Training:** live charts, health alerts, checkpoints → Inspector, rewards,
    generations, dataset.
  - **Inspector:** views 1–5, device picker, "vs" side-by-side for two checkpoints.
  - **Runs:** table, filter, tags, notes, archive, delete, CSV export, overlays,
    config diff, lineage.
  - **Agent:** chat + tools + approvals, provider/model picker (OpenRouter, OpenAI,
    Azure via `.env`); `fresnel/agent/`, `docs/agent.md`, ARCHITECTURE §14.12.
  - **Weight-space:** edit programs (agent- or user-written), budget, ΔW, held-out
    scoreboard, replay, compare (`WeightSpaceTab.tsx`, `docs/weight-space.md`, §14.14).
  - Stores: `useGraphStore` (with history), `useRunStore`, `useNavStore`
    (cross-tab intents: `go(tab, {checkpoint|runId})` / `take(key)`).
- **Examples** (`examples/graphs/`): `nanogpt_logit_lens`, `arith_sft`,
  `arith_dpo`, `arith_grpo`, `arith_pipeline`. DPO and GRPO start from the SFT
  checkpoint via `models.from_checkpoint` with `run:latest-sft`-style refs.
  `arith_pipeline` runs SFT → GRPO → DPO **in one graph and one run**: chained
  trainers become stages of a `fresnel.train.Pipeline` (ARCHITECTURE §14.11,
  `docs/objectives.md` "The pipeline").
- **Docs** (`docs/`, index in `docs/README.md`): one per part. Each ends with
  `## Your notes`, which belongs to the user; never edit it.
- **ARCHITECTURE.md §14:** amendments 1–10 from 2026-11-30, covering the node
  set, the `reward` port, Objective, checkpoint format, storage, API, Inspector,
  the `device` ParamKind and serving. New contract changes go there and are
  flagged to the user.

### 8.3 Exactly where the last session stopped

1. **The user approved** `pip install transformers` and **downloading GPT-2
   small** (`openai-community/gpt2`, about 550 MB, into the default
   Hugging Face cache).
   - transformers 5.24.1 was installed on the laptop.
   - The GPT-2 download **never started**: the user interrupted it to move
     machines. On the server, `requirements.txt` brings in transformers. The
     download was approved, but the approval was for the laptop, so confirm once
     before downloading on the server.
2. **Next task: the Hugging Face GPT-2 adapter for the Inspector** (TODO High).
   Intended shape:
   - Load HF causal LMs (GPT-2 first) behind the same interface the Inspector
     views already use: `fresnel/lib/inspector/model.py` plus the `Hookable`
     protocol in `fresnel/lib/models.py` (`layer_modules()` in depth order),
     with a tokenizer-backed encode and decode in place of the char `vocab`.
   - Expose it as a checkpoint ref such as `hf:gpt2` in
     `/inspector/checkpoints`, so the UI needs no new code path.
   - Keep `transformers` imported lazily inside `lib/`, never in the core.
   - Tests use a tiny randomly initialised GPT-2 config, so they need no
     download; mark any real-weights test `slow`.
   - Update `docs/inspector.md`.
   - Before building, check how far the tied-unembedding and LayerNorm
     assumptions in `lens.py` carry over to GPT-2's `ln_f` / `lm_head`.
3. After that, in the user's stated order:
   - **Weight-space v0 built** (2026-12-01). Remaining: `wsp.*` nodes. Was: the **Weight-space tab** (ROADMAP Phase 9: ΔW heatmaps, the edit program
     as a node graph). `mockui/wsp.html` is the visual target. The worked example and the v0 plan
     (a CPU rank-1 edit of a planted fault in an arithmetic model, scored on a
     held-out split) are in ROADMAP Phase 9 under "Worked public example".
   - **Agent harness built** (2026-12-01): profiles (`general` / `inspect` /
     `planner`), markdown skills, evaluation, dataset download, and plugins
     (agent-written nodes and `inspect_*` analyses, tested out of process,
     installed only after approval). See `docs/agent.md`, `docs/plugins.md`,
     ARCHITECTURE §14.13. Agent memory and sub-agents come later.
   - **Agent v0 is built** (2026-11-30): one agent, no sub-agents. Not yet tried
     against a real model; the first paid call is the user's.
   - **Phase 4c benchmarks** (added 2026-12-01 by the user): dataset → AI-assisted
     preprocess → model → eval → record → compare. Not started.
   - **MCP is deferred** by the user's decision.
   - **Swarms (Phase 10) are parked.** Don't plan or build them.

### 8.4 Gotchas learned the hard way

- **DuckDB** lets only one process hold the file. `Storage` opens and closes a
  connection per operation (use `with storage:` to batch). Never hold a
  connection for a whole run (`tests/test_storage.py`).
- `api/main.py` has a `/health` route function named `health`. Import the
  runtime module as `from fresnel.runtime.health import check as health_check`,
  never as `health`, or the route shadows it and `/metrics` crashes.
- `FRESNEL_HOME` is read at call time (`control.py:55`). Tests monkeypatch
  `control.FRESNEL_HOME`. The DB lives at `<home>/runs.duckdb`.
- Trainer params differ by trainer. For example, `train.sft` has no
  `log_every`, and an unknown param fails validation by design.
- `device` validation is **syntax only** (`ports.py` `DEVICE_PATTERN`), because
  the core is torch-free. Defaults: model nodes `cpu`; data and trainer nodes
  `inherit`.
- The Inspector caches loaded models per (checkpoint, mtime, device).
- UI inspector calls go through `ipost` in `ui/src/api/client.ts`, which
  injects the Inspector's device. New inspector endpoints should use it too.
- The `ParamSpec.required` semantics are inconsistent between
  `ARCHITECTURE.md` §4 and §7 (open TODO).
- `useRunStore.attach` should seed status from `GET /runs/{id}` before the
  first WebSocket tick (open TODO).

### 8.5 How the user likes to work

- The user sets direction in short, sometimes voice-typed messages ("wait space"
  means weight-space, "NCP" means MCP), and expects Claude to carry a plan
  through autonomously with brief status updates.
- The user decides product direction. Claude pushes back on scope creep, names
  the failure mode, and flags contract changes.
- Each session ends with an entry in `updates.md`. `TODO.md` stays ≤30 lines.
- Commit only when asked.

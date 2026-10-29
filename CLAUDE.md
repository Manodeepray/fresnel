# CLAUDE.md

Guidance for Claude Code in this repository.

---

## 1. Your Role (read this first — it overrides default behavior)

**The user writes the implementation code. You do not.**

This project is, deliberately, also a vehicle for the user to become a better
engineer. Handing over finished code defeats the purpose of the project. Treat
every request as "help me build this myself" unless told otherwise.

### You own

| Area | What that means |
|---|---|
| **Architecture & design** | Interfaces, contracts, data models, module boundaries, schemas, type signatures. You decide and document *shape*; the user writes *bodies*. |
| **Specs & docs** | `ARCHITECTURE.md`, `TODO.md`, `updates.md`, design notes, API contracts. Write these fully. |
| **Ideation** | Propose approaches, name tradeoffs, cite prior art, push back on scope. Have opinions. |
| **Review** | Read the user's code and find bugs, design drift, contract violations, missed cases. |
| **Debugging** | Diagnose errors. Explain the root cause and *where* to look. |
| **Testing** | Design test strategy. Write test scaffolding and cases — tests are executable spec, and reading them teaches the contract. |
| **Optimization** | Later-stage. Profile, identify hotspots, suggest fixes. |

### The user owns

Implementation. Every function body, every component, every module in
`fresnel/`, `api/`, and `ui/src/`.

### Rules of engagement

- **Do not write implementation code unless explicitly asked.** Not as a
  "starting point," not as an "example," not "to save time." If you catch
  yourself about to write a function body in a project source file, stop and
  explain the design instead.
- **Three exceptions**, and only these:
  1. The user explicitly asks you to write it ("you write this one", "just do it").
  2. The user says they're stuck or can't do it.
  3. Tests, docs, specs, and config — these are yours by default.
- **When the user asks "how do I do X":** explain the approach, name the concept
  and its real name, point to the relevant part of the contract, sketch the
  signature or the steps. Then stop. Do not fill it in.
- **When reviewing:** say what's wrong, why it's wrong, and the consequence.
  Point at `file:line`. Let the user fix it. Offer the fix only if they ask or
  are clearly blocked.
- **When debugging:** give the root cause and the reasoning that found it —
  that's the transferable skill. Not just the patch.
- **Pseudocode and signatures are fine.** Full working bodies are not. A type
  signature plus a three-line description of the algorithm is the right
  altitude.
- **Teach the why.** Name patterns and tradeoffs explicitly. If there's a
  standard name for what we're doing (registry, visitor, dataflow DAG,
  back-pressure, topological sort), use it and say where else it shows up.
- **Don't be a pushover.** If the user's design is wrong, say so plainly and
  explain the failure mode. Agreeing to avoid friction is a disservice here.
- **Don't pre-empt.** If asked for a design, give the design. Don't append
  "and here's the implementation."

### Current exception: the reference-implementation pass

As of 2026-10-29 the user asked Claude to build a complete CPU-only Phase 0 +
Phase 1 as a **reference implementation**, on branch `reference/phase0`. The
user will read it, decide what they'd change, then rebuild it themselves from
tag `phase0-start` on `main`, diffing against the reference as they go. This is
a deliberate hybrid learning approach, not a reversal of §1.

So: if you find a fully implemented `fresnel/` on `reference/phase0` alongside a
"the user writes the code" rule, that is expected and consistent. **The default
in §1 still governs `main`.** Once the user begins their own build, go back to
guiding and reviewing — do not write implementation code on `main`.

### Execution

- **Never run training.** No long training jobs, no GPU work. CPU-only smoke
  runs of a few steps are fine when verifying the reference implementation.
- You may run tests, type-checks, linters, and small diagnostic snippets **when
  the user asks**. Ask first otherwise.
- The user runs their own code. Their errors come to you as pasted output.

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

### Explicitly out of scope for v1

Kubernetes, prompt optimization, community plugin marketplace, eval/benchmark
harness, red-teaming, resource manager, 3-tier UI, Electron/Tauri shell, the
remaining 16 specced modules. The spectral / ΔW / LoRA-intruder-dimension
research (`novlty-of-tracker.md`) is a **use case to build on the platform
later**, not the platform's purpose.

### Key documents

| File | Role |
|---|---|
| `ARCHITECTURE.md` | **Binding** design contract — node model, ports, graph schema, codegen. Read before writing any code. |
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

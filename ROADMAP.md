# FRESNEL — Roadmap

v1 is Phases 0–3. Phases 4–9 come after (Phase 10, swarms, is parked). Each one ends with something that **works**, not something that's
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

## After v1 — FRESNEL as an open tool anyone can drive

**Goal.** Anyone can train a model, run interpretability on it, watch interp
*during* training, and add their own interp tools, in a way that feels intuitive.
They can do all of it by hand, with an agent's help, or fully automated, and
the three modes are interchangeable.

**The one design rule: agents use the same surface as humans.** A graph is a
JSON file, running is compile → subprocess, and control is the CLI and the
control file. An agent running an experiment edits a graph, launches it, and
reads metrics, the same way a person does. There is no agent-only back door. That makes
manual, assisted, and automated runs equivalent by construction, the same way
UI and script runs already are.

### Phase 4 — Training breadth: the whole TRL toolbox, fully visualized

Training is not just SFT. FRESNEL should cover what Hugging Face **TRL** offers:
**SFT · DPO · ORPO · KTO · reward modeling · PPO · RLOO · GRPO**, and the recipes
built on them: **RLHF** (reward model + PPO or RLOO) and **RLVR** (GRPO with
verifiable, programmatic rewards).

- **One node per trainer** (`train.sft`, `train.dpo`, `train.grpo`, …) are thin
  wrappers over TRL, which is the load-bearing principle again. Add **reward
  nodes** (reward model, a verifiable reward function such as an exact-match or
  unit-test checker, an LLM judge) that plug into the RL trainers.
- **Integration point:** TRL trainers own their loop, so FRESNEL hooks in through a
  `TrainerCallback`. It emits the step-event stream, honors the control file
  (pause → checkpoint first), and feeds observers. The interp tools from v1 keep
  working during any of these trainers.
- **Visualize everything, end to end:**
  - **Dataset:** sample browser, prompt and completion length histograms,
    chosen vs rejected pairs, and the chat template as rendered.
  - **Rewards:** mean and distribution per step, per-reward-function breakdown, and
    reward vs KL.
  - **RL health:** KL to reference, policy entropy, advantage stats, clip fraction,
    and completion length over time.
  - **Generations table:** sampled completions with their rewards, filterable by
    step and searchable. This is where reward hacking shows up.
  - **Losses and learning rate,** as before.
- **W&B is first class:** every run logs to W&B (`report_to="wandb"`) as well as
  local DuckDB, with links from the UI to the W&B run. The local UI is still fully
  interactive offline.

**Done when:** you can build an SFT → GRPO-with-verifiable-reward pipeline
on the canvas, run it on a small model, and inspect data, rewards,
generations, and losses live in FRESNEL and in W&B.

### Phase 4b — Custom objectives: distillation and training from papers

*Added 2026-11-30 at the user's request. This is a plan, not a spec. Build it one
objective at a time.*

**The extension point already exists.** Every trainer is an `Objective`
(`fresnel/lib/objectives.py`: `bind(model, dataset, device)`, `step(model, step)
-> ObjectiveOutput(loss, metrics, probe, samples)`, `describe()`). `TrainLoop`
owns control, checkpoints and observers, and the objective owns only the loss.
So a method from a paper takes **one objective class, one factory in
`fresnel.train`, one `ProcessNode`, one test, and one section in
`docs/objectives.md`**. It needs no loop and no UI code: the Training tab shows
whatever metrics and samples the objective returns.

**Distillation family, in build order** (all CPU-testable on the arithmetic task):

1. **Logit KD** (Hinton et al., 2015). Takes a new `teacher: MODEL` input, usually
   a `models.from_checkpoint`. Loss is `α·τ²·KL(teacher_τ ‖ student_τ) + (1−α)·CE`.
   Demo: a 4-layer teacher distilled into a 1-layer student.
2. **Self-distillation.** The teacher is the student's own EMA, or an earlier
   checkpoint of the same run (Born-Again Networks, Furlanello et al., 2018). It
   needs no second model, so it is the cheapest one to try.
3. **Context distillation.** The teacher sees a hint the student doesn't (for
   example "carry=1" in the prompt), and the student learns to act as if it had
   the hint. Same model, two inputs.
4. **On-policy distillation / GKD** (Agarwal et al., 2024). The student samples and
   the teacher scores each token (reverse KL). It reuses GRPO's sampling code.
5. **Representation distillation.** Match the residual stream at layer *l*
   through the Inspector adapter's sites. Combined with Inspector view 4, this
   can distill *one direction* only. That is the bridge to Phase 9.

**Visualize:** teacher–student agreement, per-token KL heatmap, the logit lens
for teacher and student side by side, and `weight_diff(student_init, student)`.

**"Bring your own paper":** `docs/objectives.md` gets an "adding an objective"
recipe with a skeleton to copy. User objectives load from a plugin path (needs
a small registry change, flagged when built). Later, the Phase 7 agent can draft
an objective and its test from a paper, and a human reviews the diff. It uses
the same surface as a human and has no back door.

**Constraints kept:** a teacher is a `MODEL` input, not a second trainer.
Multi-stage recipes (SFT → GRPO → DPO) are one graph since 2026-11-30: chained
trainers run as stages of one run (ARCHITECTURE §14.11,
`examples/graphs/arith_pipeline.json`). Chaining separate runs through
`run:<id>` checkpoint refs still works.

**Done when:** KD from a 4-layer to a 1-layer model on arithmetic runs on CPU,
the student gets within a few points of the teacher's val accuracy, and the
whole thing is visible in the Training tab.

### Phase 4c — Benchmarks: evaluate any model on any dataset (added 2026-12-01, user request)

**Why.** The most basic experiment is missing: take a model, take a dataset,
get a score, compare. Every other phase (training, interp, WSP) needs it to say
"this helped". Today scoring exists only for the arithmetic task
(`evaluate_checkpoint`, WSP `heldout_eval`).

**The pipeline** (each step a node and a library function; the agent drives
the same nodes, the "AI-assisted" part is writing the preprocess step):

1. **Dataset:** download or load (`fresnel download dataset`, HF `hf:repo`,
   local file). Formats: JSONL, CSV/TSV, Parquet, HF `datasets`, plain text.
2. **Preprocess:** map raw records to one canonical eval record
   `{id, prompt, answer | choices + label, meta}`. A mapping is a small Python
   function (`def to_record(row) -> dict`), written by hand or by the agent
   after it looks at a sample of rows, tested out of process on those rows
   (the same install path as plugins). Saved, so reruns are byte-identical.
3. **Model:** a FRESNEL checkpoint, a WSP edit, or a downloaded HF model.
4. **Eval:** generate or score (exact match, multiple-choice log-likelihood,
   regex extract, an LLM judge later) with a seeded, logged config. Standard
   benchmarks (MMLU, GSM8K, …) go through **lm-evaluation-harness**: FRESNEL
   orchestrates it, it does not reimplement benchmarks.
5. **Record:** an eval is a run (`kind: eval`): config, per-example rows, and
   the score in DuckDB, so the Runs table, tags and lineage already work.
6. **Compare:** a leaderboard (models × benchmarks), per-example diffs between
   two models (which questions flipped), confidence intervals so a 1-point
   change on 200 items isn't read as progress.

**UI:** an Eval tab (dataset preview raw → preprocessed side by side, the
leaderboard, the per-example diff) and `eval.*` canvas nodes.

**Scope guard.** One canonical record shape, one runner, lm-eval-harness for
anything standard. No home-grown benchmark zoo, no eval DSL.

**Done when:** a user (or the agent) points FRESNEL at a CSV it has never seen
and an HF model, gets a preprocess function that passes its test, a scored
eval run, and a comparison against a second model, with the flipped examples
listed.

### Phase 5 — Tracking you can trust

- **The workspace is a git repo.** Graphs, custom tools, and configs are tracked
  as text. Checkpoints, DuckDB, and artifacts stay out of git and are referenced
  by run id.
- **Provenance.** Every run records the commit it was launched from, plus the
  generated `run.py`. Any result traces back to the exact graph and code.
- **Lineage.** "Forked from run X at step Y", for resume-with-changes and
  branching experiments.
- **Comparison view.** Overlay metrics across runs, diff two runs' graphs, and
  add tags and notes.

**Done when:** you can pick any two runs, see what differed (graph diff and
code diff), and see how their curves differ.

### Phase 6 — FRESNEL as a tool for any agent (MCP server)

- `fresnel mcp` exposes the library as MCP tools: list nodes · read/edit graph ·
  validate · compile · run · pause/resume/stop · query metrics · read artifacts ·
  list runs and diffs.
- This is the "plugin for Claude". Claude Code, Claude Desktop, or any MCP
  client can drive FRESNEL. It's the cheapest phase and the highest leverage.
- Agent edits are commits, on an agent branch by default.

**Done when:** from Claude Code you can say "train the small GPT with logit lens
every 200 steps and pause if loss spikes", and it happens, visible on the canvas.

### Phase 7 — The in-app agent and sub-agents

- **Agent panel** next to the canvas, built on the Claude Agent SDK and using
  the same MCP tools as Phase 6. The model provider is pluggable.
- **Sub-agents** with narrow jobs:
  - *experiment designer*: builds and edits graphs from a description
  - *run monitor*: watches the step stream and pauses or checkpoints on anomalies
  - *interp analyst*: reads logit-lens and other artifacts, explains them in plain language
  - *tool author*: writes a new interp tool as a library function plus a registered node, with tests
- **Autonomy levels** per session: *suggest* (agent proposes, you click) ·
  *ask* (agent acts after approval) · *auto* (agent acts and you review after).
  Starting long runs and deleting things always ask, unless explicitly allowed.
- **Activity and change view.** A side window shows the agent's timeline (every
  tool call, file edit, and run launched), a live diff of code and graph changes,
  and the canvas updating as the agent edits it.
- **Review like a PR.** Agent work lands on a branch, and you merge, cherry-pick, or
  discard it.

**Done when:** you can hand the agent a goal, watch every change it makes live,
and accept or reject its work as a diff.

### Phase 8 — Accessibility

- Experiment **templates**: train a tiny GPT · logit lens during training ·
  compare two optimizers · fine-tune and watch what changes.
- Every node carries a plain-language "what this shows / how to read it".
- A guided "add your own interp tool" flow, by hand or via the tool-author agent.
- Docs and a demo for people new to interpretability.

### Phase 9 — Weight-space programming (WSP) with an agent

> **Status 2026-12-01: v0 built** (`docs/weight-space.md`). Edit programs
> (`def edit(ctx)`, written by the agent or a person) run out of process under a
> forward-pass budget; ΔW, held-out scoring, keep/discard; the tab and the
> `weight-space` agent profile. Still to do from the plan below: the `wsp.*`
> canvas nodes (the program as a graph), the metrics workspace, git commit per
> edit, benchmark scoring beyond arithmetic (needs Phase 4c).

**What WSP is.** An LLM agent reads a target model's weights and probes its
behavior, then edits the weights directly from a plain-language goal. There is
no gradient descent and no training loop. The agent builds its own algorithm,
often from existing tools (probing, direction extraction, projection, rank-1
edits, ablation), and applies it. The reference case is MIT CSAIL's "Sparks of
Weight-Space Programming" (late 2026). Given 50 forward passes, the agent traced
Qwen3.5-0.8B's repetition loops to one direction written by layer 15 and 19 MLPs. It
subtracted that direction from 64 columns each (0.016% of weights), and MATH-500 went
from 7.9% to 48.1%. Follow-up work is mixed: it works on small networks with a
single fault, but not on already well-trained models. These figures come from
secondary coverage and preprints and have not been checked against the paper.

**Worked public example (read 2026-11-30):**
[Xananthium/Qwen3.8-Weight-Space-Programming](https://github.com/Xananthium/Qwen3.8-Weight-Space-Programming)
("Calmer Qwen", Apache-2.0, single author with AI assistance; edits made by
hand, not by an agent). It edits a 27B quantized Qwen to cut repetitive
re-checking in reasoning traces.

- **Pipeline:**
  1. Write a few contrast pairs, productive vs repetitive (4 in V1, 6 in V2).
  2. Capture the residual stream `h` and the MLP-down input `x` per pair.
  3. Per layer, `u` = the mean of the normalized pair differences.
  4. Score columns: `p_j = uᵀW[:,j]` and `s_j = mean_i[(x_rep − x_prod)_{i,j}·p_j]`;
     keep the top 64.
  5. Apply `W ← W − α·u·cᵀ`, with `c_j = p_j` on the kept columns and 0
     elsewhere. This is rank one, on layers 49, 50 and 51, with α = 0.25 / 1.5 / 0.25.
  6. V2 adds a layer-18 correction whose coefficients come from a closed-form
     ridge fit.
- **Results are weak and mixed, which the authors admit:**
  - On 32 HLE questions: 3/32 → 4/32.
  - On a 24-question GSM-style arithmetic set: 24/24 → 23/24.
  - Token savings on some panels, more tokens on others.
  - The panels were small, reused, and seen during selection.

**What FRESNEL takes from it:**

- Each step above is a `wsp.*` node over a library function. Most already
  exist: `find_direction` and `locate_direction` in
  `fresnel/lib/inspector/directions.py`, and `weight_diff` with ΔW rank-1
  energy in `fresnel/lib/inspector/weights.py`. Still missing: column scoring,
  the rank-1 edit, and a held-out evaluate step.
- Its weakness becomes our design rule. **The Evaluate node uses a held-out
  split that the edit pipeline never sees, and several seeds.** The scoreboard
  shows which data each choice was tuned on, so a 3/32 → 4/32 result can't be
  mistaken for a real gain.
- **v0 runs on CPU against our own models.** Train `arith_sft`, add a planted
  fault (for example a repetition or a wrong carry), find it with contrast pairs,
  remove it with a rank-1 edit, and score it on held-out problems. The method is
  the same as above, it is fully reproducible, and it runs in seconds. Real
  models come afterwards via the HF adapter.

**Why it fits FRESNEL.** A WSP program is a dataflow graph, so the agent's
script is a FRESNEL graph that compiles to readable Python like any other.
The user can see exactly what the agent is doing: inference, then extract a
vector, then subtract it, step by step.

- **New node family (`wsp.*`).** These are thin wrappers over library functions:
  - Probe (budgeted forward passes)
  - Capture activations
  - Extract direction (mean difference / PCA)
  - Locate (layers, columns)
  - Edit (subtract, project out, rank-1, scale, ablate)
  - Evaluate (benchmarks)
  - Export checkpoint

  The agent can also write new ops through the tool-author path from Phase 7.
- **WSP tab:**
  1. **Program graph:** the agent's script as nodes, live as it executes.
  2. **Change view:** ΔW heatmaps per layer and column, % of weights changed,
     norms, and variance.
  3. **Metrics workspace:** a separate panel for metrics that the user or agent
     writes, plotted over any selection of layers, tensors, or runs.
  4. **Scoreboard:** before and after on benchmarks, failure modes (for example,
     % of runs that hit the length cap), and forward-pass budget used.
  5. **Side-by-side replay:** base vs edited outputs.
- **Safety rails:**
  - Edits never touch the original weights. Each edit is a new checkpoint plus a
    stored ΔW and a git commit.
  - The forward-pass budget is enforced by the runtime, not trusted to the agent.
  - Every edit is reversible by subtracting its ΔW.

**Done when:** an agent, given a model and a goal, produces a visible WSP graph
that edits the model. The tab shows what changed and whether it helped, and
the edit can be ejected as a script or reverted.

### Phase 10 — Swarms at scale — ⛔ NOT IN THE CURRENT PLAN

> Parked on purpose. The user is still learning this area and will bring the design.
> Do not plan, spec, or build anything here until they do.

Recorded from the user (2026-11-30), in their words where possible:

- **Sub-agents ≠ swarm.** Sub-agents live *inside* one agent session (Phases 7 and 9).
  A **swarm** is a separate setup that scales to **thousands** of agents.
- Expected building blocks: **Hugging Face**, **"Legion"**, a **GitHub repo**, and a
  **"message group repo"**. These are the user's terms, to be clarified when they return to this.
- Swarms and engines (how a swarm is created and run) will be added **at the very end**.

### Open questions for this layer

- Agent-written tool code runs inside the training process. Hook failures are
  already silent, but the code can still do anything. Run new tools in a sandbox
  or dry run before merging?
- Git backend: shell out to `git` (simple, transparent) or use `dulwich` (no
  system dependency)?
- Cost controls for auto mode: token budget per session, compute budget per run.
- Which MCP tools need approval no matter what the autonomy level is?
- WSP: how to represent ΔW compactly (sparse column sets, low-rank factors)? How to
  stop an edit from overfitting to the probe set (held-out eval set by default)?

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

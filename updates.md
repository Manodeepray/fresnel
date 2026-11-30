# FRESNEL — Session Updates Log

> Renamed from ProceduralInterp on 2026-10-29. Entries before that date use the
> old name and reflect the superseded 22-module platform scope.

---

## Session: 2026-12-01 (cont. 13) — Weight-space programming v0 + Phase 4c added (Claude wrote all code)
### Context
User: "letswork on weight space programming tab and fininnsh it as well". Mid-build
the user corrected the design: the agent must write the edit program itself
("how can u hard code"). Rebuilt as a harness for agent/user-written programs,
with the rank-1 contrast recipe demoted to a starter template. Then the user
asked to add a basic benchmark pipeline as a roadmap phase (Phase 4c).
Earlier in this session (before compaction): downloads docs/CLI, plugin
palette dropdowns, saved agent nodes, NodeEditor modal.
### Files Read
`ROADMAP.md` (Phase 9 plan), `mockui/wsp.html` (visual target), `fresnel/lib/inspector/model.py`,
`fresnel/lib/objectives.py` (`sample`, `_logits`), `fresnel/runtime/checkpoints.py`, `compare.py`,
`fresnel/agent/{lab_tools,profiles,tools}.py`, `ui/src/components/ui.tsx`, `ui/src/tabs/registry.ts`, docs index/api/agent.
### Files Created / Edited
- `fresnel/lib/wsp.py` (new): toolbox — `Budget`, `capture`, `contrast_direction`, `score_columns`, `rank1_delta`, `apply_deltas`, `contrast_rank1`, `projection_trace`, `heldout_eval`, `save_edited`. `fresnel/wsp.py` façade.
- `fresnel/runtime/wsp_worker.py` (new): out-of-process runner, `Ctx` API, metering pre-hooks, `result.json`.
- `fresnel/runtime/wsp.py` (new): `run_program`, template, ΔW diff + heatmap, held-out scoring, list/read/accept/discard, `compare`.
- `api/wsp.py` (new) + mount in `api/main.py`.
- `fresnel/lib/inspector/model.py`: `write_modules(layer)`.
- `fresnel/agent/lab_tools.py`: 5 weight-edit tools + precheck; `profiles.py`: `weight-space` profile; `skills/weight-edit.md` (new).
- UI: `tabs/WeightSpaceTab.tsx` (new), `registry.ts`, deleted `tabs/Placeholders.tsx`; `api/{types,client}.ts`; `useNavStore` `agent` intent + `AgentTab` handoff.
- `tests/test_wsp.py` (new, 10 tests).
- Docs: `docs/weight-space.md` (new), `docs/README.md`, `api.md`, `agent.md`, `placeholder-tabs.md`.
- `ARCHITECTURE.md` §14.14 (WSP contract, flagged). `ROADMAP.md`: Phase 9 status, new **Phase 4c benchmarks**. `CLAUDE.md` scope line + §8. `TODO.md`.
### Key Decisions Made This Session
- WSP method is never fixed in FRESNEL; FRESNEL owns budget, isolation, held-out scoring, exact ΔW, storage.
- Attempts are ordinary run dirs (`wsp-<hex8>`), so Runs/lineage/Inspector work unchanged.
- Phase 4c wraps lm-evaluation-harness for standard benchmarks; the AI-assisted part is a tested `to_record(row)` mapper. This replaces "eval/benchmark harness" in the v1 out-of-scope list (user's call).
- Verified: ruff, mypy (93 files), `pytest -m "not slow"` green, `npm run build` green. Live smoke on a copy of the existing SFT run: template ran in 0.04 s, but that base gets ~1% right, so there was nothing to contrast (no edit) — WSP needs a better-trained base to show anything.

## Session: 2026-12-01 (cont. 12) — "W is not a function" in the Agent tab (Claude wrote all code)
### Context
On the server, a new Agent session showed the ErrorBoundary with "W is not a
function". It could not be reproduced locally: the same commit, a fake
Azure-compatible model (tool call → result → reply), and a new session all
render fine in headless Chrome. Mapped every bare `W(` in the local bundle via
its source map: none is in our code (React effect-cleanup / transition
internals), and every Agent tab effect returns undefined or a function. Most
likely the server's `node_modules` differ, so its bundle (and the minified
names) differ from the lockfile build. Fix: make the next error self-locating.
### Files Read
- `ui/src/tabs/AgentTab.tsx` (all effects), `ui/src/components/ErrorBoundary.tsx`, `ui/vite.config.ts`
- `react-dom-client.production.js` (what calls a minified `W`), `ui/package-lock.json` (React versions)
### Files Created / Edited
- `ui/vite.config.ts`: `build.sourcemap: true`, so production traces name real source lines.
- `ui/src/components/ErrorBoundary.tsx`: shows the component stack and the top stack frames under the message.
- `docs/placeholder-tabs.md`: notes both.
- `ui/src/tabs/AgentTab.tsx`: Timeline scroll effect and ModelPicker setText effect now have block bodies.
### Key Decisions Made This Session
- No speculative fix to AgentTab: no code path in it produces this error. Ask
  the user to `npm ci` (exact lockfile install) + rebuild; if it repeats, the
  error box now says where.
- **Root cause found** (the new error box + source map paid off at once):
  `Timeline`'s `useEffect(() => end.current?.scrollIntoView(...))` returned
  scrollIntoView's result. Newer Chrome/Edge return a Promise there; React
  called it as the effect cleanup. Fixed with a block body (also on the
  `setText` effect, for consistency). Rule: effects always use `{ }` bodies.

## Session: 2026-12-01 (cont. 11) — agent harness, part 2 (Claude wrote all code)
### Context
Finished the harness the user asked for: skills, training + evaluation loop,
dataset download, agent-written nodes and interp tools, and agent profiles
(inspect, planner) that later agent kinds plug into. Agent memory: later.
### Files Read
- `ui/src/api/types.ts`, `ui/src/api/client.ts`, `ui/src/tabs/AgentTab.tsx`: where sessions are created, to add the profile picker
- `docs/agent.md`, `docs/inspector.md`, `docs/api.md`, `docs/README.md`, `ARCHITECTURE.md` §14, `CLAUDE.md` §8: to update them
- `fresnel/agent/{loop,tools,lab_tools,profiles,skills}.py`, `fresnel/runtime/{plugins,checkpoints,evaluation,datasets}.py`, `fresnel/registry.py`: line pointers for docs
### Files Created / Edited (all by Claude)
- `fresnel/runtime/plugins.py` (new): install = stage, import/contract check in a subprocess, pytest in a subprocess, then copy + load; list, PYTHONPATH, `inspect_function`
- `fresnel/registry.py`: `load_plugins`, `reload_plugin`, `plugin_errors`; plugin dirs remembered by `load_builtin_nodes`; same-class re-registration allowed
- `fresnel/runtime/launch.py`, `fresnel/cli.py`, `api/main.py`: enable home plugins; runs get the plugin dir on PYTHONPATH
- `fresnel/runtime/checkpoints.py` (new; moved out of `api/inspector.py`, which now delegates): listing, `run:` ref guard, model cache
- `fresnel/lib/evaluate.py`, `fresnel/runtime/evaluation.py` (new): `evaluate_checkpoint` = val loss, held-out/train accuracy, samples
- `fresnel/runtime/datasets.py` (new): URL / `hf:` download, 50 MB cap
- `fresnel/agent/skills.py` + `skills/*.md` (new): 5 built-in skills, user overrides in `<home>/skills/`
- `fresnel/agent/lab_tools.py` (new): 15 tools (evaluate, inspect_*, datasets, plugins, skills)
- `fresnel/agent/profiles.py` (new): `BASE_PROMPT`, `Profile`, general/inspect/planner
- `fresnel/agent/loop.py`, `tools.py`, `__init__.py`, `api/agent.py`: session `profile`, `usable()`, `/agent/config` lists profiles + skills; `@tool` params positional-only
- `ui/src/api/{types,client}.ts`, `ui/src/tabs/AgentTab.tsx`: profile picker (fixed per session), profile shown in session list
- `tests/test_harness.py`, `tests/fixtures/plugin_lowercase.py` (new): 15 tests
- Docs: `docs/plugins.md` (new), `docs/agent.md` (profiles, skills, harness tools, fixed pointers), `docs/inspector.md`, `docs/api.md`, `docs/README.md`
- `ARCHITECTURE.md` §14.13 (contract change: `fresnel_plugins` import root), `CLAUDE.md` §8.3, `TODO.md`
### Key Decisions Made This Session
- Plugins live in the FRESNEL home, not the repo; untested code never enters the server process. Installing is an `act` tool, so it always asks.
- Evaluation rebuilds only the run's data node by calling its target; that's one factory call, not a graph interpreter.
- Checkpoint refs only (`run:<id>/<tag>`), never paths, for every agent tool.
- Profiles are the extension point for future agent kinds (sub-agents and memory build on them later).
- Real downloads tested after the user's OK: tiny Shakespeare by URL (1.1 MB, 65 chars, loads as `char_dataset`) and 1 MB of `hf:roneneldan/TinyStories`, both in `.fresnel/datasets/`. Installed `datasets` 5.2.0 and added `datasets>=3.0` to the `hf` extra (`pyproject.toml`) and `requirements.txt`. Real LLM calls still not run.
- Azure provider (`fresnel/agent/providers.py`): accepts the `openai` library's env names (`AZURE_ENDPOINT`, `API_VERSION`, ...; case/underscore-insensitive, `AZURE_ALIASES`), keeps internal-gateway endpoints as given (`_azure_base`), is offered even without a deployment (type it in the model box). Tests in `tests/test_agent.py`; `.env.example` and `docs/agent.md` updated. The user's server `.env` uses `AZURE_ENDPOINT` + `API_VERSION`.
- White screen when talking to the agent on the server: the Agent tab rendered event data directly, so a reply whose `content` is a list of parts (some Azure API versions) crashed React and blanked the app, and kept crashing on reopen. Fixes: `content_text` in `fresnel/agent/providers.py` flattens list content; `asText` + null guards in `ui/src/tabs/AgentTab.tsx`; new `ui/src/components/ErrorBoundary.tsx` wraps every tab in `App.tsx`, so a render error shows a message plus "try again" instead of a white screen. Test in `tests/test_agent.py`.
- Added `requirements.lock` (pip freeze of the passing env, minus torch/nvidia) and a backtracking section in `docs/install.md`: the server's `pip install -e ".[all,dev]"` was backtracking.

## Session: 2026-11-30 (cont. 10) — agent harness, part 1 (Claude wrote all code)
### Context
User asked for an agent harness: skills, dataset download, launch + evaluate loop, agent-written nodes ("install after approval"), an inspect agent, and profiles (planner etc.). Launches always ask. Stopped part-way when the usage limit was reached.
### Files Read
registry.py, nodes/base.py, nodes/data.py, runtime/launch.py, api/inspector.py, lib/inspector/*, lib/tasks.py, lib/data.py, lib/objectives.py, lib/models.py, agent/loop.py, agent/tools.py: to design the harness.
### Files Created / Edited
- `fresnel/registry.py`: `load_plugins`, `reload_plugin`, `plugin_errors`; `load_builtin_nodes` also loads remembered plugin dirs; re-registering the same class from a reloaded module is allowed.
- `fresnel/runtime/plugins.py` (new): `install(name, code, test_code)` runs an out-of-process import check and pytest from a staging dir, then installs to `<home>/plugins/fresnel_plugins/`; `list_plugins`, `pythonpath`, `inspect_function`.
- `fresnel/runtime/launch.py`: `prepare` enables plugins; the child gets the plugins dir on PYTHONPATH.
- `api/main.py`, `fresnel/cli.py`: enable plugins at startup.
- `fresnel/runtime/checkpoints.py` (new): `list_checkpoints`, `checkpoint_path`, `load_model` (cache) moved out of `api/inspector.py`, which now delegates to them.
- `fresnel/lib/evaluate.py` (new): `evaluate(model, dataset)` gives val loss, val/train accuracy and samples.
### Key Decisions Made This Session
- Plugins are a contract change (new import root `fresnel_plugins`, PYTHONPATH in runs). This still needs its ARCHITECTURE §14.13 entry and `docs/plugins.md`.
- Untested agent code is never imported into the server process.
### Remaining (next session)
Runtime `evaluate_checkpoint(ref)` (rebuild the dataset from the run's graph.json) + façade export; agent tools (evaluate, inspector views, list/download_dataset, write_node, list_plugins, load_skill); skills `fresnel/agent/skills/*.md` + `<home>/skills/`; profiles (general/inspect/planner) + Session.profile + UI picker; system prompt for the plan→launch→watch→evaluate loop; tests for plugins/checkpoints/evaluate; docs (agent.md, plugins.md, inspector.md), §14.13, CLAUDE.md §8.

## Session: 2026-11-30 (cont. 9) — Agent v0 (Phases 6–7): tools, loop, providers incl. Azure, Agent tab

### Context
The user asked to build the agent part, using an OpenRouter or OpenAI key from
`.env`, then to add an Azure OpenAI client and let the user list and choose
models from the configured services. v0 scope: a self-hosted loop in the
FRESNEL server, one agent, no sub-agents, no MCP. No real model calls were made.

### Files Read
- `api/store.py`, `api/main.py`: to move GraphStore and mount the router
- `fresnel/runtime/{launch,control,storage,health}.py`: what the tools wrap
- `ui/src/tabs/{registry.ts,Placeholders.tsx}`, `ui/src/store/{useGraphStore,useNavStore}.ts`, `ui/src/components/ui.tsx`, `ui/src/api/client.ts`: UI wiring
- `docs/{README,api,placeholder-tabs}.md`, `ARCHITECTURE.md` §14, `CLAUDE.md`, `TODO.md`: doc updates
- `.env` (variable names only, values redacted): confirmed OpenRouter + OpenAI keys are set

### Files Created / Edited (all written by Claude)
- **Created** `fresnel/agent/{__init__,tools,loop,providers}.py`: tool registry
  with read/edit/act risks; autonomy suggest/ask/auto; loop with an approval
  queue and `MAX_STEPS=24`; sessions as JSON in `<home>/agent/`; one
  OpenAI-compatible client for OpenRouter, OpenAI, Azure (deployment URL +
  `api-key` header) and custom URLs; `list_models` for the picker.
- **Moved** `api/store.py` → `fresnel/runtime/graphstore.py` so the tools don't
  import the API layer; `api/main.py` import updated.
- **Created** `api/agent.py`: config, models, sessions CRUD + PATCH, messages,
  approval, `WS /ws/agent/{id}`; mounted in `api/main.py`.
- **Created** `tests/test_agent.py`: 20 tests, all with a scripted provider (no network).
- **Created** `ui/src/tabs/AgentTab.tsx`: sessions, provider/model picker,
  autonomy toggle, timeline, approval panel, canvas reload after edits.
  `tabs/registry.ts` now uses it; the placeholder was removed from `Placeholders.tsx`.
- **Edited** `ui/src/api/{types,client}.ts`: agent types, `api.agent.*`, `openAgentStream`.
- **Edited** `pyproject.toml` (new `agent` extra), `requirements.txt`
  (python-dotenv), `.gitignore` (`!.env.example`). **Created** `.env.example`.
- **Created** `docs/agent.md`. **Edited** `docs/{README,api,placeholder-tabs}.md`,
  `ARCHITECTURE.md` (§14.12), `CLAUDE.md` §8, `TODO.md`.

### Live test (user-approved, same session)
- Started a server on a throwaway `FRESNEL_HOME` in the scratchpad, never the real home.
- Model listing worked against both services: 55 OpenAI models, 374 tool-capable OpenRouter models.
- OpenAI `gpt-4o-mini` direct: 429, no credits on the account. Handled cleanly (session status `error`).
- OpenRouter `llama-3.1-70b-instruct`: emits tool calls as prose. Not usable.
- OpenRouter `openai/gpt-4o-mini`: full loop works (list → read → edit → approve → summary); WebSocket ticks stream every state.
- Fixes from it, by Claude: `edit_graph` `copy_from` (copying needed several edits);
  `PRECHECKS` dry run so a doomed edit returns to the model without asking you
  (`fresnel/agent/{tools,loop}.py`); 2 new tests (22 total); `docs/agent.md` updated.

### Key Decisions Made This Session
- Tools wrap only public FRESNEL functions: no agent-only back door.
- `act` tools (launch, pause, stop) always ask for approval in v0, even in `auto`.
- In `suggest` mode, non-read tools are not offered at all (fixed a bug where they still queued for approval).
- Azure deployments are listed from `.env` because Azure's list API needs management credentials.
- Keys never leave the server; a test asserts `/agent/config` contains none.
- Verified: full `pytest -m "not slow"`, `ruff check` + `format --check`, `mypy` (76 files), `npm run build`.

---

## Session: 2026-11-30 (cont. 8) — Per-stage counters; pipeline example loads on the canvas

### Context
The user asked for two fixes: (1) a counter for each training stage, because
the step counter only reached the end of the current stage; (2) the pipeline
example did not load properly on the canvas.

### Files Read
- `ui/src/store/useGraphStore.ts` (`fromDoc`), `ui/src/components/Canvas.tsx` (`isValidConnection`), `examples/graphs/arith_grpo.json`: diagnosing the canvas load.
- `ui/src/components/ui.tsx` (`Pill`), `ui/src/styles/tokens.css`, `fresnel/runtime/control.py` (`list_runs`): for the UI.

### Files Created / Edited (all by Claude)
- **Canvas load bug.** `examples/graphs/arith_pipeline.json` had no `pos` fields, so all nodes stacked at (0, 0). It also lacked `fresnel_version` and `created_at`.
  - Added both fields and laid the nodes out.
  - New `ui/src/store/layout.ts` (`needsLayout`, `layeredLayout`). `fromDoc` now auto-arranges any graph with missing or colliding positions.
- `fresnel/lib/train.py`:
  - `Pipeline(steps=[...])` pre-lists every stage as `pending` with planned ranges.
  - `remaining_after`.
  - `total_steps` now covers the whole run.
  - The status gains `stage_step` and `stage_steps`.
  - Stages after a stop are marked `skipped`.
  - The console line shows `grpo 50/150`.
- `fresnel/graph/compile.py`: `_emit_pipeline` passes `steps=[...]` from each trainer's resolved `steps` param.
- `ui/src/api/types.ts`: `stage_step`/`stage_steps`, plus `StageInfo.steps` and the `pending`/`skipped` statuses.
- `ui/src/tabs/TrainingTab.tsx`: the header shows the overall counter and the stage counter. `StageStrip` now draws cards with a counter and a progress bar.
- Tests:
  - `tests/test_pipeline.py`: 3 new tests covering planned totals and per-stage counters, `skipped` after a stop, and a step-count mismatch.
  - `tests/test_compile.py`: asserts `steps=[600, 150, 150]`.
- Docs: `docs/objectives.md`, `docs/training-tab.md`, `docs/ui-canvas.md`, and `ARCHITECTURE.md` §14.11.

### Verification
- pytest (full), ruff, mypy and `npm run build` are green.
- Smoke run of 4 steps per stage: the log shows `1/12` from step 1. The final status is `finished 12/12`, `dpo 4/4`, with every stage `done`.

- Follow-up: the user asked how to delete connections. Only Backspace worked, and nothing said so. `ui/src/components/Canvas.tsx` now also accepts the Delete key, removes a wire on double-click (undoable), and shows a hint at the bottom-left. Documented in `docs/ui-canvas.md`.

### Key Decisions Made This Session
- The compiler, not the runtime, supplies the planned step counts. It already knows them, and a hand-written `Pipeline` without them still works.
- Auto-layout runs only when positions are missing or collide. Graphs laid out by hand are never moved.

---

## Session: 2026-11-30 (cont. 7) — Multi-stage training in one graph

### Context
The user asked whether one graph could run "sft then grpo then dpo…, multiple
training". Claude proposed chained trainer stages as one run, and the user said
"do this version". Built on the laptop: CPU only, a smoke run of 4 steps per stage.

### Files Read
- `fresnel/runtime/control.py` (`resolve_run_ref`, `latest_run`, `write_status`): ref resolution and the status format.
- `fresnel/runtime/observer.py` (`begin`/`finish`), `fresnel/lib/logging.py` (DuckDB/W&B loggers): observer lifetime. W&B calls `finish()` in `on_run_end`, so observers must begin and finish once per pipeline.
- `fresnel/graph/{emit,compile,validate}.py`, `fresnel/nodes/{base,train}.py`, `fresnel/lib/train.py`: the code being changed.
- `fresnel/runtime/compare.py`, `examples/graphs/arith_{sft,dpo,grpo}.json`, the `tests/test_{validate,compile,objectives}.py` helpers, and `ui/src/tabs/TrainingTab.tsx` plus `ui/src/api/types.ts`.

### Files Created / Edited (all by Claude)
- `fresnel/lib/train.py`: new `Pipeline` and `Stage` classes. `TrainLoop` gains `stage=`, a shared run context and control, and a global step offset. `_loop` keeps a `local` step for the schedule, eval and checkpoint cadence, and a global `step` for everything else. Checkpoint labels are prefixed with the stage. `total_steps`, `_write_status` (adds `stage`/`stages`), and a `start()` that skips after a stop, begins and finishes observers once, and writes the terminal status and run-level `final.pt` only at the end.
- `fresnel/train.py`: exports `Pipeline` and `Stage`.
- `fresnel/nodes/base.py`: `ProcessNode.stage_arg` and `output_attrs` (the `model` port → `<var>.model`). `emit` honours `ctx.var_name`.
- `fresnel/nodes/train.py`: a `model` output on every trainer. Docstring updated.
- `fresnel/graph/emit.py`: `EmitContext.var_name`.
- `fresnel/graph/validate.py`: `_check_process_nodes` now accepts chains and rejects unchained trainers and transforms downstream of a stage. New `_data_ancestors`.
- `fresnel/graph/compile.py`: `_emit_pipeline`, `stage_name`, `_control_expr`. `pipeline` is a reserved name. Single-trainer output is unchanged.
- `fresnel/runtime/control.py`: `run:latest-<t>` prefers `<t>_final.pt`.
- `fresnel/runtime/compare.py`: the trainer column joins all trainers with " → ".
- `ui/src/api/types.ts` (`stage`, `stages`, `StageInfo`) and `ui/src/tabs/TrainingTab.tsx` (`StageStrip`).
- `examples/graphs/arith_pipeline.json` (new): arithmetic → nano_gpt → sft 600 → grpo 150 → dpo 150, with the lens and DuckDB logger.
- Tests:
  - `tests/test_pipeline.py` (new, 5 tests): step axis and observer lifetime, checkpoint names and final status, stop skips later stages, bad stage names, the stage-aware `latest` ref.
  - `tests/test_compile.py::TestPipeline` (5 tests).
  - `tests/test_validate.py`: the two-process test now expects the chain error, plus chained-valid and transform-downstream tests.
- Docs and plans:
  - `ARCHITECTURE.md`: §6 table row; §14 amendment 11, with amendment 4 marked superseded.
  - `ROADMAP.md`: the Phase 4 constraint line.
  - `docs/nodes-and-codegen.md`, `docs/objectives.md` and `docs/training-tab.md` updated.
  - `TODO.md` and `CLAUDE.md` §8.

### Verification
- pytest (whole suite), ruff and mypy (70 files) are green, and `npm run build` succeeds.
- CPU smoke of `arith_pipeline.json` at 4 steps per stage, run through `fresnel run -f`:
  - Steps 1–12 are continuous in DuckDB, with one run row.
  - Checkpoints are `sft_/grpo_/dpo_{step,final}` plus `final.pt`.
  - The status is `finished`, with all three stages `done`.

### Key Decisions Made This Session
- **One run, several stages.** This beats one run per stage because charts, pause and stop, and observers stay continuous. It is the user-approved contract change (§14.11).
- **Each stage has its own optimizer and schedule.** Warmup and decay restart per stage, because DPO and GRPO want a different lr from SFT.
- **Observers attach to the whole pipeline**, whichever stage's `steps` they are wired to. One list, which is simple. Per-stage observers can come later if anyone needs them.
- **No transforms downstream of a stage yet.** Emitting transforms between stages is possible, but nothing needs it today.

---

## Session: 2026-11-30 (cont. 6) — Remote serving, per-node devices, tab gaps through Runs

### Context
The user approved the "2, 1, 3" plan: remote access first, then per-node GPU
selection, then the remaining gaps in Canvas, Training, Inspector and Runs.
MCP is skipped. Weight-space and Agent are for tomorrow. The user also asked
for a brief README for GitHub that credits Claude. All code and docs below were
written by Claude; the user wrote none of it.

### Files Read
- `fresnel/graph/ports.py`, `fresnel/nodes/{models,train,data}.py`: existing device params (choice kind)
- `fresnel/lib/{models,train,tasks,data}.py`: where devices are resolved and tensors moved
- `fresnel/runtime/{control,storage,compare}.py`: status writes, DuckDB schema, run summaries
- `api/{main,runs,inspector,training}.py`: where to attach new endpoints
- `ui/src/{App.tsx,api/*,store/useGraphStore.ts,components/{Inspector,Palette,Canvas}.tsx,tabs/*}`: UI integration points
- `docs/*.md`: to update the affected docs in place

### Files Created / Edited (all by Claude)
- **Remote** (first half; see the cont. 5 follow-up for details): `api/serve.py` (new), `fresnel serve`,
  token gate, `metrics_db()` puts the DB at `.fresnel/runs.duckdb`, `run -f` exits at the run's end,
  `docs/install.md` and `docs/remote.md` (new), `tests/test_serve.py` (new).
- `README.md`: replaced with a 36-word blurb, a credit line ("Built entirely by Claude (Opus 5.5)") and links.
- **Devices**
  - `fresnel/lib/devices.py` (new): `resolve_device(device, like)` handles `auto` and `inherit`; `list_devices()`; `memory_gb()`.
  - `fresnel/graph/ports.py`: new ParamKind `device` with `DEVICE_PATTERN` validation.
  - `fresnel/nodes/{models,data,train}.py`: switched to `ParamSpec("device")`. Model nodes default to `cpu`; data and trainer nodes default to `inherit`.
  - `fresnel/lib/train.py`: the trainer inherits the model's device and logs an explicit move; logs `gpu_mem_gb` on CUDA; records the device in status.
  - `fresnel/lib/{tasks,data}.py`: `inherit` means data stays on CPU.
  - `fresnel/lib/models.py`: `resolve_device` moved out to `devices.py`.
  - `fresnel/models.py`: façade exports `list_devices`.
  - `api/system.py` (new): `GET /system/devices`.
  - `api/inspector.py`: validates `device`.
  - `examples/graphs/*.json`: trainer device set to `inherit`.
  - UI: `components/DeviceSelect.tsx` (new); `Inspector.tsx` uses it for device params; `InspectorTab.tsx` gets an "on" picker; `api/client.ts` gets `devices()` and `inspectorDevice` merged into inspector POSTs.
  - `tests/test_devices.py` (new).
- **Canvas**
  - `Palette.tsx`: search; Enter adds the first match.
  - `useGraphStore.ts`: undo/redo history with coalescing.
  - `Canvas.tsx`: keyboard shortcuts for undo/redo.
  - `App.tsx`: ↶/↷ buttons; tab state moved to the new `store/useNavStore.ts`.
- **Training**
  - `fresnel/runtime/health.py` (new): 6 alert rules.
  - `api/main.py`: `/metrics` returns `alerts`. Fixed a name clash: the `/health` route had shadowed the `health` module, which ruff caught.
  - `TrainingTab.tsx`: Alerts banner, checkpoints row with "open in Inspector", accepts a run id from other tabs.
  - `tests/test_health.py` (new).
- **Inspector**
  - `InspectorTab.tsx`: "vs" second checkpoint renders the view side by side; accepts a checkpoint from other tabs.
- **Runs**
  - `fresnel/runtime/meta.py` (new): tags, notes, archived in `<run>/meta.json`; `delete_run`, which refuses live runs.
  - `storage.py`: `delete_run`.
  - `compare.py`: rows carry the meta fields.
  - `api/runs.py`: `PATCH /compare/runs/{id}/meta` and `DELETE /compare/runs/{id}`.
  - `RunsTab.tsx`: filter, show archived, CSV export, expandable row (tags, notes, archive, delete, open in Training).
  - `tests/test_meta.py` (new).
- **Docs**
  - `docs/device.md`: rewritten.
  - Updated: `docs/{training-tab,runs-tab,inspector,ui-canvas,api,runtime,nodes-and-codegen,README}.md`.
  - `ARCHITECTURE.md` §14: amendments 9 (`device` ParamKind) and 10 (serve, DB location, CORS).
  - `TODO.md`: ticked remote, devices and tab gaps; added the transformers-install question.

### Follow-up (same session): dependencies
- User approved installing transformers: `pip install "transformers>=4.44"` into `.venv` gave 5.24.1; torch stayed at 2.15.0+cpu.
- `requirements.txt` (new): mirrors `.[all,dev]` with version floors; comments explain the GPU torch index.
- `pyproject.toml`: new `hf` extra (transformers), included in `all`; `httpx` added to `dev` because TestClient needs it.
- `docs/install.md`: requirements.txt route; `hf` row; httpx noted.
- `TODO.md`: the install question becomes the adapter task.
- Full pytest and mypy pass afterwards.

### Follow-up (same session): handoff to the server
- The user interrupted the GPT-2 download, which **never started** (no `gpt2` in the HF cache), to continue on another machine in a new Claude session.
- `CLAUDE.md`:
  - §6 gains the install routes, `fresnel serve`, `run -f` and `FRESNEL_HOME`.
  - New **§8 "Current state & handoff"** covers what exists, where the last session stopped (next task: the HF GPT-2 adapter and its intended shape), gotchas and working style. The next session should trim §8 once it has picked up.
- `claude-setup/` (new):
  - `README.md`: steps on the new machine.
  - `restore.sh`: copies memory into `~/.claude/projects/<slug>/memory`; tested against a scratch config dir.
  - `memory/`: copies of the auto-memory.
- Auto-memory:
  - `feedback_coding_restrictions.md` was rewritten. The stale "never run Python" rule is superseded; the current rule is "no training/GPU; tests and CPU smokes OK; ask before networked actions".
  - New `project_server_move.md`.
  - `MEMORY.md` index updated.
- Before the push, checked: about 6 MB of git history, no secrets, no large binaries in the working tree. Nothing committed.

### Follow-up (same session): WSP reference
- Read the public repo Xananthium/Qwen3.8-Weight-Space-Programming (via a web-fetch agent).
- `ROADMAP.md` Phase 9 gains a "Worked public example" note: its pipeline and math (rank-1 `W − α·u·cᵀ` on chosen MLP-down columns), its weak and mixed results, and the FRESNEL v0 plan (CPU, planted fault in the arithmetic model, held-out evaluation).
- `CLAUDE.md` §8.3 now points to it.

### Key Decisions Made This Session
- **`device` is its own ParamKind, not a `choice`.** The real choices (`cuda:0..N`) depend on the server, so the canvas fills them from `/system/devices`. Validation checks syntax only, because the core stays torch-free.
- **`inherit` is the default for trainers and datasets.** Picking a GPU on the model node is then enough. Datasets stay on CPU, and batches are moved per step.
- **Health rules live in Python, not the UI.** They can be tested, they work headless, and the API serves them with the metrics. The rules are few and conservative on purpose.
- **Notes and tags live in `meta.json` beside the run, not in DuckDB.** They travel with the run directory. Archive is the soft delete; delete is hard, confirmed, and refused while the run is live.
- **Cross-tab hand-offs go through `useNavStore` intents**, so no tab imports another.
- **No Hugging Face adapter yet.** It needs `pip install transformers`, which is networked, so the user decides.
- Verified with the full pytest suite, ruff, mypy (69 files) and `npm run build`. A live smoke ran 12 CPU steps under `fresnel serve`, then exercised metrics + alerts, meta PATCH, checkpoint list, lens with `device=auto`, and DELETE.

---

## Session: 2026-11-30 (cont. 5) — Overnight build: Phase 1–4 working on CPU, Inspector 1–5, Runs tab, docs/

### Context
The user asked, before sleeping, for: every tab at least as a placeholder; enough for a
small network to train on CPU (with GPU via a `device` setting); a build through Phase 4
plus Inspector views 1–5; modular code; and a `docs/` folder written alongside the code
so they can recreate each part. During the session they also asked for: a plan for
distillation and custom objectives from papers; canvas screenshots plus a check of
pause/resume/eject (the buttons were not showing); and the Runs tab built, with an
explanation of what it is for. **All code this session was written by Claude.**

### Files Read
- `CLAUDE.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `TODO.md`: contract and rules before building.
- `fresnel/**` (graph, nodes, registry, runtime, lib), `api/*`, `ui/src/**`: to extend them and to write the docs with accurate `path:line` pointers.
- `tests/*`: existing contract, compile, and runtime tests.

### Files Created / Edited (all by Claude)
- **Library**: `fresnel/lib/tasks.py` (arithmetic task + dataset preview), `fresnel/lib/objectives.py`
  (Objective protocol; SFT/DPO/GRPO), `fresnel/lib/rewards.py`, `fresnel/lib/inspector/`
  (model adapter + lens, attention, patching, directions, weights), `fresnel/lib/train.py`
  (TrainLoop drives objectives; samples/dataset artifacts), `fresnel/lib/models.py`
  (`from_checkpoint`, `resolve_device`; ref resolution moved to runtime). Façades:
  `fresnel/{inspector,rewards}.py` (new), `fresnel/{__init__,train,models,data}.py`.
- **Nodes**: `fresnel/nodes/{train,models,data}.py` (SFT/DPO/GRPO, from_checkpoint, arithmetic), `fresnel/nodes/rewards.py` (new), `fresnel/graph/ports.py` (`REWARD`), `fresnel/registry.py`.
- **Runtime**: `fresnel/runtime/storage.py`: short-lived DuckDB connections + lock retry (**fixes live-metric reads failing while a run is training**) and `flush` reconnecting (it used to drop rows). `fresnel/runtime/control.py`: `resolve_run_ref`, `latest_run(before=)`. `fresnel/runtime/compare.py` (new): run summaries, lineage, param diff. `fresnel/runtime/launch.py`.
- **API**: `api/main.py` (+WS reads inside `with storage:`, routers), `api/inspector.py`, `api/training.py`, `api/runs.py` (`/compare/*`), `api/store.py` (serves `examples/graphs/` read-only).
- **UI**: tab registry (`ui/src/tabs/registry.ts`). Canvas (`Canvas`, `FresnelNode`, `Palette`, `Inspector`, `RunPanel`, `RunControls`, `EjectModal`, `MetricChart`, `LogitLensPanel`, `ui.tsx`). Tabs: `TrainingTab`, `InspectorTab` + `ui/src/inspector/*View.tsx` + `views.ts`, `RunsTab` (new), and `Placeholders` (Weight-space, Agent). `ui/vite.config.ts`: **`ws: true` on the `/api` proxy** (without it the run WebSocket never connected, status showed "unknown", and the control buttons stayed disabled). The old chart/layout components were removed.
- **Examples**: `examples/graphs/arith_{sft,grpo,dpo}.json`.
- **Tests**: `tests/test_{objectives,inspector,api_tabs,storage,compare}.py` (new), `tests/test_contract.py`. 289 pass; ruff and mypy (strict) are clean; `npm run build` passes.
- **Docs** (new, docs-alongside-code rule): `docs/README.md` (index) + `overview`, `library`, `objectives` (includes the Phase 4b distillation recipe), `nodes-and-codegen`, `runtime`, `api`, `ui-canvas`, `training-tab`, `inspector`, `runs-tab`, `placeholder-tabs`, `device`. Each ends with `## Your notes`.
- `CLAUDE.md` §1/§1b (role change + docs rule). `ROADMAP.md` (Phase 4b: distillation / self-distillation / paper objectives). `ARCHITECTURE.md` §14 (contract amendments, flagged). `TODO.md` (rewritten). `README.md` (status).
- `mockui/{v2,training,wsp}.html` (from earlier in the day).

### Verified in a real (headless) browser
Canvas run → pause at step 34 (`paused.pt` written, step frozen) → resume → stop at step 145 (`final.pt`) → eject shows the run's `run.py`. Training-tab controls are the same. Runs tab: lineage `grpo1 ← sft1`, overlay, and diff. Only CPU smoke runs; no long training.

### Key Decisions Made This Session
- Trainers are **objectives** plugged into one `TrainLoop`, so pause/checkpoint/observer invariants hold for every trainer.
- Multi-stage pipelines are chained graphs (`run:latest-sft`), not several process nodes in one graph (kept the §6 rule).
- Lineage is derived from run directories. There is no experiments table.
- DuckDB stays (zero-infra); concurrency is solved with short-lived connections, not a server.
- Known gaps (in TODO): `fresnel run -f` hang, cwd-relative DB path, TRL adapter, Distill objective, GPU untested.

### Follow-up (same session)
- `docs/install.md` (new, Claude): requirements, pip extras, GPU torch note, UI install, run commands. Indexed in `docs/README.md`.
- Answered: per-node device selection, remote GPU over SSH, agent/MCP plan, and what is left per tab. Proposals await the user's yes/no; no code changed.

---

## Session: 2026-11-30 (cont. 4) — Training tab mock; Training vs Inspector

### Context
The user asked how the Inspector differs from the Training tab, then for a training tab mock.
Agreed definition: **Training** is one live run over time (data, rewards, losses, RL
health, interp observers summarized over steps). **Inspector** is one model at one
moment, in depth (any HF model, mid-run checkpoint, or WSP-edited checkpoint; interp
tools on chosen prompts; no training). They link: a Training checkpoint opens in the Inspector, and
WSP edits what the Inspector found.

### Files Created / Edited (all by Claude)
- `mockui/training.html` (new): a SFT → GRPO (RLVR) pipeline, TRL trainer picker, reward
  functions (verifiable, regex, agent-written), a dataset sample and length histogram, six
  charts (reward ± sd, reward per function, loss, KL with alert, entropy, completion
  length), a generations table with per-reward scores and a flagged reward-hack row, interp
  during training (logit-lens layer × step, attention entropy), a Monitor agent alert with
  actions, checkpoints → Inspector, and a W&B link. The data is illustrative.

---

## Session: 2026-11-30 (cont. 3) — TRL training phase, swarms parked, WSP mock

### Context
The user (1) described swarms (distinct from in-agent sub-agents, scaling to thousands,
using Hugging Face, "Legion", a GitHub repo, and a "message group repo") and said they
are still learning about them, so record but **keep out of the current plan**;
(2) asked for training to cover the whole TRL toolbox (SFT, DPO, PPO, GRPO, RLVR,
RLHF, …) with dataset → reward → loss visualization and W&B; (3) asked for a mock of a
simple WSP tab.

### Files Created / Edited (all by Claude)
- `ROADMAP.md`: new **Phase 4: Training breadth (TRL)** covering per-trainer nodes,
  reward nodes, `TrainerCallback` integration, dataset/reward/RL-health/generations
  views, and first-class W&B. Post-v1 phases renumbered: tracking 5, MCP 6, agent 7,
  accessibility 8, **WSP 9**. **Phase 10, swarms**, is rewritten as ⛔ NOT IN THE CURRENT
  PLAN, recording the user's notes only. Cross-references fixed.
  Note: earlier `updates.md` entries refer to the old numbering (WSP = 8, swarms = 9).
- `CLAUDE.md` §4 and key-docs row, `TODO.md`, memory: synced to the new numbering.
- `mockui/wsp.html` (new): the WSP tab. It shows goal, target, an enforced forward-pass
  budget, agent lanes, and hypotheses. The program graph runs Load → Probe → Capture →
  Extract direction → Locate → Project out → agent-written Loop score → Evaluate →
  Export. It also has a ΔW heatmap with per-layer norms and stats, a metrics workspace
  with a selectable metric (agent-written metric marked) and a base vs edited plot, a
  scoreboard, side-by-side replay, generated code, and Accept / Try α / Discard. The
  data is illustrative.

### Key Decisions Made This Session
- TRL trainers integrate through `TrainerCallback`, because TRL owns the loop. Codegen and
  pause-checkpoint invariants still hold.
- Swarms stay parked until the user brings the design.

---

## Session: 2026-11-30 (cont. 2) — v2 mock + weight-space programming phases

### Context
The user asked for a mock of the post-v1 product, then introduced the "main thing":
**weight-space programming (WSP)**. In WSP, agents analyze a target model, then
write and run scripts that edit its weights directly without training. The user wants the edit
program shown as nodes, ΔW heatmaps and variance, a separate metrics area
(including agent-written metrics), scoreboards, and a swarm view. Claude researched WSP
(MIT CSAIL "Sparks of Weight-Space Programming", follow-ups, TabbyML
playground). The user said swarms and engines come next and they have ideas for them.

### Files Read
- Web: DataCamp, TabbyML playground, arXiv 2611.08070, The Register, MindStudio,
  EPFL EEG/ECG study (Snowflake post returned 403)

### Files Created / Edited (all by Claude)
- `mockui/v2.html` (new): post-v1 mock with a canvas showing agent-added nodes, a
  model inspector (logit-lens grid, attention heads, residual norms), and an
  agent panel with sub-agents, a tool-call feed, and a git diff with merge/discard.
  The old mock files are unchanged.
- `ROADMAP.md`: Phase 8 (WSP with an agent: what it is, `wsp.*` node family,
  five-part tab, safety rails, done-when), Phase 9 (swarms, a placeholder
  pending the user's design), and WSP open questions.
- `CLAUDE.md`: key-docs row and the §4 "After v1" summary now cover Phases 4–9.
- `TODO.md`: added WSP mock and Phase 9 tasks.

### Key Decisions Made This Session
- A WSP program is a FRESNEL graph. It reuses codegen and eject instead of being a
  separate system.
- Edits are always new checkpoints plus a stored ΔW and a commit, so they are reversible. The
  forward-pass budget is enforced by the runtime.
- Phase 9 is left deliberately unwritten until the user gives their swarm and engine ideas.

---

## Session: 2026-11-30 (cont.) — role change + post-v1 agent roadmap

### Context
After `/init`, the user asked to find the old mock UI, code, and design. Claude
found them and sent screenshots. Then the user gave three-line and five-line project
summaries. The user then set two changes:
1. **Role change.** "I don't really care about learning to code because I'm doing
   it separately. What I want is to build a very good tool with your help."
   Claude now writes the implementation.
2. **Post-v1 vision.** A Claude-like agent harness with sub-agents, alongside
   manual use (manual, assisted, or automated), a "plugin for Claude", live windows
   showing code and repo changes, and git-style tracking of everything the agent changes.
   The user also asked whether experiment tracking exists. Answer: the basics do (run
   dirs with graph, run.py, and status, plus DuckDB runs/metrics/artifacts/alerts tables).
   Comparison, tags, and code provenance do not.

The user said a "most important thing" is still to come. It has not been given yet.

### Files Read
- `mockui/*` (rendered to PNG with headless Chrome in the scratchpad, sent to user)
- `reference/` tree, `git show --stat 595f301 / 5f7a406`: to locate old code and specs
- `fresnel/runtime/control.py` (`RunDirs`), `fresnel/runtime/storage.py`: to confirm what tracking exists
- `ROADMAP.md`, memory files: before editing

### Files Created / Edited (all by Claude)
- `ROADMAP.md`: added "After v1" with the design rule (agents use the same surface
  as humans) and Phases 4–7: git-backed tracking/provenance/comparison, an MCP
  server, the in-app agent and sub-agents with autonomy levels and an activity/diff
  view, and accessibility. Also added open questions. The learning track was left in place.
- `CLAUDE.md`: rewrote §1 (Claude writes implementation, still pushes back,
  never runs training, verifies with tests/lint). Added `ROADMAP.md` to key docs.
  Added an "After v1" summary to §4.
- `TODO.md`: replaced the reference-pass/rebuild plan with current priorities.
- Memory: rewrote `feedback_claude_role.md`, extended `project_fresnel_direction.md`,
  updated the `MEMORY.md` index.

### Key Decisions Made This Session
- Retired the "user writes all code" rule and the `phase0-start` rebuild plan.
- Agent layer is post-v1, ordered: tracking → MCP → in-app agent → accessibility.
  Tracking comes first because agent work needs provenance and reviewable diffs.
- The branch question (make `reference/phase0` the main line) is left to the user.

---

## Session: 2026-11-30 (/init — CLAUDE.md commands + code map)

### Context
User ran `/init`. CLAUDE.md already existed, so I extended it instead of
replacing it.

### Files Read
- `CLAUDE.md`, `README.md`, `pyproject.toml`: existing guidance, dev commands, tool config
- `ui/package.json`, `ui/vite.config.ts`: UI scripts, dev port, `/api` proxy
- `fresnel/cli.py`, `fresnel/train.py`, `api/main.py`, `fresnel/runtime/launch.py`, `tests/conftest.py`: CLI surface, façade pattern, API role, launch path, registry fixture
- `ARCHITECTURE.md` (§2–3, headings), `TODO.md`: layering and execution model

### Files Created / Edited
- `CLAUDE.md` (Claude): added the standard `/init` header; added §6 Commands
  (pytest/single test/ruff/mypy, `fresnel` CLI, uvicorn, Vite) and §7 Code map
  (layering, façade vs `lib/`, node→registry→compile path, launch path, runtime
  channels, UI stores, what each test file covers). §1–§5 unchanged.
- `updates.md` (Claude): this entry.

### Key Decisions Made This Session
- Kept the role contract (§1) as the first section. Commands and the code map
  go after it, so §1 still overrides default behavior.

---

## Session: 2026-10-29 (project reset — reframe, role change, restructure)

### Context

Full project reset. The user asked for an audit of what had been done, then
reframed the project's direction, then changed Claude's role in it.

Three things happened, in order:

1. **Audit.** The project was design-complete and code-empty: ~340 KB of
   specification (22 modules) against ~7.5 KB of working code, 140 empty
   placeholder files, and one example that had been run once. Two earlier
   attempts in-tree showed the same pattern — the narrowest (`logits analysis
   tool`) was the only one that produced a working artifact; the ambitious one
   (`delta weight`) stayed empty. Diagnosis: scope was the constraint, not
   capability. Also found that the previous session's log was incomplete — the
   React UI, `api/standalone.py` and the actual training run were never logged.
2. **Reframe.** Scope changed from "22-module interpretability platform" to a
   **node-graph visual IDE for training and interp experiments** (ComfyUI/n8n in
   spirit). Goal is accessibility, not research novelty. Project renamed to
   **FRESNEL** (the user's own name for it in `modification.md`).
3. **Role change.** The user now writes all implementation code. Claude does
   architecture, specs, tests, review, debugging, and ideation — explicitly to
   serve the user's goal of becoming a better engineer.

### Files Read

- `TODO.md`, `updates.md` — progress tracking state; found the 2026-05-06 entry incomplete
- `modification.md` — raw scope notes; the "BY ME" section and "MAIN MODIFICATION" are the real statement of intent, and the source of the name FRESNEL
- `novlty-of-tracker.md` — spectral/RMT/ΔW novelty analysis; identified as the original research thesis, now deferred
- `delta weight/00-projectflow.md`, `README.md` — prior attempt, near-empty
- `logits analysis tool/` — `commands.md`, `extract_logits.py`, outputs; prior attempt that *worked*, 1.2 GB of real GPT-2 logprobs
- `ui/src/App.tsx`, `ui/package.json`, `api/standalone.py` — unlogged work from the previous session
- File-size census across the whole tree — established the design/code imbalance

### Files Created / Edited — all by Claude

- `CLAUDE.md` — **rewritten.** New §1 "Your Role" defining the collaboration contract (user implements; Claude designs/specs/tests/reviews/debugs), with explicit rules of engagement and three exceptions. §4 rewritten for the node-graph reframe plus an explicit out-of-scope list and a spec-discipline warning. §5 records the new architecture decisions.
- `ARCHITECTURE.md` — **new, binding.** v1 contract: the thin-wrapper principle, layer/dependency structure, port and param types, the three node kinds, `Capture` declarations, graph JSON schema, validation rejection cases, registry, codegen pipeline and target output shape, runtime (events, control protocol, storage), the six v1 nodes, test strategy, six open questions, build order. Contains interfaces and type signatures only — no function bodies, per the role contract.
- `ROADMAP.md` — **new.** Four phases, each with a "done when it runs" criterion, plus a parked-scope list and a learning track (concepts per phase, codebases to read, papers).
- `TODO.md` — **rewritten twice.** Now Phase 0 only, ~25 lines, tasks tagged `(u)`/`(c)`.
- `README.md` — **new.** Public-facing: what it is, why, the three shaping design decisions, dev setup, repo map.
- `reference/README.md` — **new.** Explains that `reference/` is a library and not a backlog, with a table of what each superseded spec contains and what `old-core/` is worth mining for.
- `pyproject.toml` — **new, at root.** Hatchling build, `fresnel` 0.1.0, **zero core dependencies** (deliberate: Phase 0 must be installable anywhere), optional groups `train`/`storage`/`wandb`/`api`/`dev`/`all`, plus ruff, pytest and mypy config in one file.
- `fresnel/` — package skeleton created: `graph/`, `nodes/`, `runtime/`, `lib/`, each with a docstring-only `__init__.py`. **No placeholder module files** — that pattern is what produced 140 empty files.
- Memory: `feedback_claude_role.md`, `project_fresnel_direction.md` created; `MEMORY.md` rewritten (old version claimed the project was code-empty, which had become false).

### Deleted / Moved

- **Deleted 140 empty placeholder files** plus `assets/`, `docker/`, `scripts/`, `configs/`, `Makefile`, egg-info, `__pycache__`
- **Deleted 1.29 GB** of regenerable artifacts: `logprobs.npy` (1.29 GB), `token_ids.npy`, `nanogpt_interp.duckdb`, `.duckdb.wal`
- `system-design/` → `reference/specs/`
- `INTERP_TOOL_SPEC.md`, `interp-analysis-tool.md`, `gui.md`, `REQUIREMENTS_SPEC.md`, `novlty-of-tracker.md`, `PROJECT_STRUCTURE.md` → `reference/`
- `packages/core/proceduralinterp/` and `api/` → `reference/old-core/` (raw material for `fresnel/lib/`, kept in-tree so porting hook logic doesn't require `git show`)
- Project directory renamed `proceduralinterp` → `fresnel`; Claude's memory directory moved to match

### Infrastructure

- `git init -b main` (user) — the project had **no version control** through two restarts and 140-file deletions. Initial commit `595f301` captures the pre-restructure state.
- `.gitignore` written before first commit; secret scan run first (clean — no `.env`, no key-shaped strings)
- `.venv` created, `pip install -e ".[dev]"`; ruff, ruff format, mypy --strict and pytest all run clean on the skeleton

### Key Decisions Made This Session

- **Codegen is the only execution path.** Claude pushed past the user's choice of "graph compiles to Python": there is no graph interpreter at all. Run compiles a script and launches it via `subprocess.Popen(start_new_session=True)`. UI runs and script runs are identical by construction, headless is free, and the run survives the UI closing. Accepted cost: tracebacks point at generated code, so readability of generated output is a hard requirement.
- **Training is a stateful `ProcessNode`**, not a DAG step — long-lived, emits a step stream, accepts control signals. Interp tools are `ObserverNode`s subscribing to it. Two node kinds fixed in the contract from day one.
- **`Capture` declarations are the instrumentation foundation.** Observers declare what they need; the loop installs only those hooks, only on steps where that observer fires. Zero observers must mean zero overhead. This is what decides whether FRESNEL gets disabled before real runs.
- **`target` as a declared string on each node** — the node names the library symbol it wraps, which turns the thin-wrapper principle from a convention into something a test can enforce via AST inspection.
- **Exact port type matching only** in v1. No coercion, no subtyping — much harder to remove later than to add.
- **Zero core dependencies** for the library. Phase 0 (ports, registry, graph, codegen) contains no ML code and needs no GPU, so it should be installable and testable anywhere.
- **First interp tool: logit lens** — prior art that already worked, highly visual, works in both training and inference.
- **v1 is six nodes.** Ship one working graph end to end before adding a seventh.
- Spectral/ΔW/LoRA-intruder research explicitly **deferred to a use case on top of the platform**, not the platform's purpose.
- Open inconsistency flagged in `ARCHITECTURE.md` (§4 `ParamSpec` has no `required` field, §7 says registration should reject params lacking one). Left for the user to resolve while writing `ports.py`; doc to be corrected to match their decision.

---

## Session: 2026-05-06

### Context
First implementation session. User confirmed the project is design-complete but code-empty (only 7 module stubs existed). Goal: implement the core Python framework, API backbone, LLM judge, and a nanoGPT end-to-end test example. Restrictions: no Python execution, stay under 70% context.

### Files Read
- `packages/core/proceduralinterp/modules/base.py` — InterpModule ABC (lifecycle hooks protocol)
- `packages/core/proceduralinterp/modules/entropy.py` — EntropyTracker stub (pattern reference)
- `packages/core/proceduralinterp/modules/gradient_flow.py` — GradientFlowMonitor stub
- `packages/core/proceduralinterp/modules/logit_lens.py` — LogitLensDecoder stub
- All other core/api files confirmed empty (0 lines)

### Files Created / Edited
- `packages/core/proceduralinterp/models/metrics.py` — Pydantic models: MetricPoint, Alert, AlertSeverity, StepSummary (with from_module_outputs factory)
- `packages/core/proceduralinterp/models/experiment.py` — Pydantic models: RunConfig, Run (with state machine transition()), Experiment, RunState enum
- `packages/core/proceduralinterp/storage/logger.py` — MetricLogger: DuckDB persistence (3 tables: metric_points, alerts, step_summaries) + Redis pub/sub publish; silent on failure
- `packages/core/proceduralinterp/tracker.py` — Main Tracker class: attaches PyTorch forward+backward hooks, dispatches to InterpModules, calls MetricLogger; context manager support; silent_hooks=True invariant
- `packages/core/proceduralinterp/judge/criterion.py` — Criterion + CriteriaSet (loads from YAML, from_preset helper)
- `packages/core/proceduralinterp/judge/llm_judge.py` — LLMJudge InterpModule: scores model outputs via Claude API every N steps; emits alerts on fail_below threshold
- `packages/core/proceduralinterp/__init__.py` — Top-level exports: Tracker, StepSummary, Alert, Run, Experiment, RunState
- `packages/core/pyproject.toml` — Full pyproject.toml with dep groups: base, api, judge, full, dev
- `api/config.py` — Pydantic Settings with env var support
- `api/db/duckdb.py` — DuckDB connection singleton + query() helper
- `api/db/postgres.py` — asyncpg pool + fetch/fetchrow/execute helpers
- `api/db/migrations/001_init.sql` — PostgreSQL schema: experiments, runs, interventions, judge_verdicts
- `api/routers/metrics.py` — GET /metrics/{run_id}, /keys, /alerts, /loss + WebSocket /ws/{run_id}
- `api/routers/experiments.py` — POST/GET experiments, runs; PATCH run state
- `api/websocket/manager.py` — ConnectionManager (per-run broadcast) + redis_subscriber() coroutine
- `api/main.py` — FastAPI app with CORS, lifespan (Redis subscriber + DB cleanup), /health
- `examples/nanogpt_tracking.py` — Self-contained NanoGPT (4-layer, 128-dim) + char-level Shakespeare dataset + full training loop using Tracker with 3 modules; argparse CLI

### Key Decisions Made This Session
- Tracker uses PyTorch `register_forward_hook` + `register_full_backward_hook` (not nnsight by default); nnsight stays as optional backend
- MetricLogger is synchronous and DuckDB-based at the core layer; Redis is optional — training works with zero infrastructure
- LLMJudge uses duck-typed `generate_text()` interface so it's not coupled to any specific generation API
- NanoGPT example uses weight tying (tok_emb.weight = head.weight) matching nanoGPT reference
- `pyproject.toml` uses optional dep groups so users install only what they need

---

## Session: 2026-04-11

### Context
Short spec update session. User asked how to implement a persistent session manager like tmux. Discussed Python-native daemon approach (subprocess + SQLite + FastAPI + SSE log streaming) vs. tmux-first. User then requested this implementation be incorporated into Module 14 (session manager, file: `17-session-manager.md`) instead of building from scratch.

### Files Read
- `system-design/17-session-manager.md` — existing Module 17 (session manager) spec; §17.1 was tmux-first

### Files Created / Edited
- `system-design/17-session-manager.md` — rewrote §17.1 from tmux-primary to Python daemon-primary: `subprocess.Popen(start_new_session=True)` + SQLite registry + FastAPI endpoints + SSE log streaming. tmux demoted to optional overlay (`terminal_backend = "tmux"`). Updated Data Flow section and closed the tmux-in-containers open question as resolved.

### Key Decisions Made This Session
- Default implementation uses no tmux dependency: `start_new_session=True` handles process persistence; SQLite handles session registry; SSE handles log streaming. This works in Docker/K8s out of the box.
- tmux is opt-in for users who want raw terminal panes alongside the dashboard — not removed, just not required.
- Log fan-out to multiple UI clients still goes through Redis pub/sub (unchanged from prior design).

---

## Session: 2026-03-04b (mockui dashboard v2 — 4 new views + controls)

### Context
Major mock UI dashboard update based on the full 18-module system overview. Added 4 new views (Inference, Eval, Red-Team, Resources), training session controls (Pause/Resume/Restart/End), 3-tier UI switcher (Clean/Mod/Adv), health color dots on all sidebar metrics, and Session + Resources sidebar sections. Source of truth: `system-design/00-overview.md` + modules 14, 15, 17, 18.

### Files Read
- `system-design/00-overview.md` — 19-module architecture overview, new layers, session manager, resource monitor
- `system-design/14-inference-interp.md` — LogitLens, ActivationPatcher, AttentionAnalyzer, InferenceSteerer modules
- `system-design/15-evaluation-benchmarking.md` — BenchmarkRunner, MMLU/GSM8K/HumanEval/TruthfulQA, regression alerts
- `system-design/17-session-manager.md` — tmux-based session, pause/play/restart controls, session metadata
- `system-design/18-novel-analysis.md` — loss landscape, gradient trajectory, weight update, token geometry
- `mockui/dashboard.html` — existing HTML structure (full rewrite)
- `mockui/dashboard.css` — existing CSS (appended new rules)
- `mockui/dashboard.js` — existing JS (targeted edits)
- `modification.md` — scope notes (3-tier UI, pause/play/restart, color health meters)
- `REQUIREMENTS_SPEC.md` — UI/UX spec

### Files Created / Edited
- `mockui/dashboard.html` — Full rewrite: 4 new view sections (Inference, Eval, Red-Team, Resources); tier switch + training controls in topbar; health dots on all metrics; SESSION and RESOURCES sidebar sections; 4 new nav buttons
- `mockui/dashboard.css` — Appended: .h-dot health indicators, .tier-switch, .train-ctrl, .inf-grid, .eval-grid, .rt-grid, .res-grid layouts and all sub-element styles
- `mockui/dashboard.js` — Added: EVAL_BENCHMARKS/ALERTS, RT_ASR/ATTACKS/CATEGORIES, GPU_DEVICES, INF_TOKENS data; buildInference/buildEval/buildRedTeam/buildResources functions with all canvas drawers; updated VIEW_BUILDERS; added tier switch + training control event handlers to init(); uptime ticker

### Key Decisions Made This Session
- Inference view shows: logit lens heatmap + attention pattern matrix + token surprisal bar + layer activation health + steering controls + patch result
- Eval view: benchmark timeline (4 tasks), split geometry PCA scatter, results table with delta, regression alerts
- Red-Team view: ASR-over-checkpoints line chart with alert threshold, attack list with BLOCKED/BYPASSED badges, category heatmap, ASR by category bars
- Resources view: GPU utilization history (all 4 GPUs), memory profile (VRAM/RAM/Swap), CPU+IO chart, device map with temp + VRAM per device
- Training controls: PAUSE toggles to RESUME (amber state), RESTART resets step counter, END locks buttons and turns dot red
- Uptime ticker runs live in sidebar SESSION section

---

## Session: 2026-03-04 (accent color change — terracotta → pastel blue)

### Context
User requested the UI accent color be changed from orange/terracotta (`#C25934`) to pastel blue (`#a2bffe`) across all mockui files and documentation.

### Files Read
- `mockui/style.css` — CSS tokens and all terracotta usages
- `mockui/dashboard.css` — CSS tokens and all terracotta usages
- `mockui/app.js` — TERRA constant, heatColor() function, hardcoded #C25934 strings
- `mockui/dashboard.js` — TERRA constant, heatColor() function, earth-tone color palettes
- `CLAUDE.md` — stable design decisions (accent color entry)
- `design1.md`, `design2.md` — read for context (color references are descriptive, not code)

### Files Created / Edited
- `mockui/style.css` — Changed `--terra: #C25934` → `#a2bffe`, `--terra-dim: #8a3d24` → `#6a8fd4`, hover rgba updated
- `mockui/dashboard.css` — Changed `--terra: #C25934` → `#a2bffe`, hover rgba updated
- `mockui/app.js` — `TERRA` constant, `heatColor()` target RGB, one inline `#C25934` strokeStyle, querySelector for sketch cleanup
- `mockui/dashboard.js` — `TERRA` constant, `heatColor()` target RGB, earth-tone `colors` array replaced with blue shades
- `CLAUDE.md` — Accent color entry updated to `#a2bffe` (pastel blue)

### Key Decisions Made This Session
- `--terra-dim` set to `#6a8fd4` (a mid-tone blue, darker than the pastel)
- `heatColor()` now interpolates `#FAF9F5` → `#a2bffe` (RGB 162, 191, 254)
- Earth-tone series palette in `drawParamDriftCanvas` replaced with blue shades
- TERRA constant in both JS files updated; all dependent canvas draws inherit change automatically

---

## Session: 2026-03-02 (v2 specification — 18-module expansion)

### Context
Major scope expansion session driven by `modification.md`. Grew the framework spec from 9 modules to 18 modules, added 6 new `system-design/` files, updated 6 existing ones, created `TODO.md` as the canonical task tracker, and updated `CLAUDE.md` with the TODO tracking rule. Scope now explicitly includes inference interpretability (not just training), 3-tier UI (Clean/Moderate/Advanced), headless tmux operation, desktop app (Pywebview), color health meters for every metric, and training controls (pause/play/restart/end).

### Files Read
- `modification.md` — Feature/modification notes (source for all scope changes in this session)
- `INTERP_TOOL_SPEC.md` — Existing 9-module backend spec (read to understand style and what to extend)
- `interp-analysis-tool.md` — Existing tool analysis + 9 novel module specs (read to understand what to extend)
- `updates.md` — Read for insertion context
- `system-design/00-overview.md`, `01-training-dynamics.md`, `06-intervention-system.md`, `12-roadmap.md`, `13-tech-stack.md` — Read before editing

### Files Created / Edited

- **`CLAUDE.md`** — Added "TODO Tracking Rule" section (maintain `TODO.md`, keep it ≤30 lines); updated status to "v2 specification"; updated key documents list (18 modules, added modification.md and TODO.md); added 5 new stable design decisions (headless mode, dual-mode interp, 3-tier UI, desktop-first, color meters)
- **`TODO.md`** — Created. Canonical task tracker; checkbox lists grouped by priority; covers all remaining spec work for this project
- **`interp-analysis-tool.md`** — Appended Modules 10–18 (~585 lines added; 1886 → 2471 lines): inference interp, evaluation/benchmarking, prompt engineering, red-teaming, session manager, system resource manager, novel analysis suite (6 sub-modules), community plugins, RepE suite
- **`INTERP_TOOL_SPEC.md`** — Appended Modules 10–18 (~1370 lines added; 851 → 2222 lines): full typed specs with dataclasses, YAML configs, API sketches; updated tech stack table (12 new rows); updated roadmap (Phases 5–10); updated open questions (added 6 new)
- **`system-design/00-overview.md`** — Updated to v0.2: expanded vision (training + inference), added 3 new Core Philosophy rows, 8 new differentiator rows, 9-layer architecture diagram, summaries for §14–§19, new Minimal Example imports, Phases 8–10 in progress tracker, v2.0 milestone, 4 new open questions
- **`system-design/01-training-dynamics.md`** — Added cross-reference section to §18 (novel analysis) to prevent duplication; added open question about gradient direction projection
- **`system-design/06-intervention-system.md`** — Added §6.5 Dynamic Parameter Freeze Manager (freeze targets, schedule YAML, leakage detection, UI toggle); updated dependencies header
- **`system-design/12-roadmap.md`** — Added Phases 8–10 (Extended Analysis Modules, Platform Features, Community & Ecosystem); added v2.0 cross-phase milestone
- **`system-design/13-tech-stack.md`** — Added Stacks 8–9 (Desktop App, Headless/Server); added new dependency sections (desktop, session_management, evaluation, hardware, training_efficiency); added trakio to judge providers; added Desktop App Shell Comparison table
- **`system-design/14-inference-interp.md`** — Created. 7 sub-components: logit/tuned lens at inference, activation patching, attention analyzer, token log-prob analyzer, inference steering, circuit attribution, checkpoint-linked inference
- **`system-design/15-evaluation-benchmarking.md`** — Created. 7 sub-components: benchmark registry (10 built-ins), LLM-as-judge evaluator, symbolic evaluator, ground truth comparator, dataset split geometry, evaluation scheduler, leaderboard view
- **`system-design/16-prompt-engineering.md`** — Created. 7 sub-components: frontier prompt library, prompt optimizer (5 methods), template library, A/B tester, representation impact analyzer, AI-generated template formatter, prompt history
- **`system-design/17-session-manager.md`** — Created. 7 sub-components: tmux integration, 6 training controls with safe/force pause protocols, full state machine diagram, post-pause workflow table, multi-session orchestration, session persistence, distributed support (DDP/FSDP/K8s)
- **`system-design/18-novel-analysis.md`** — Created. 6 sub-components: gradient direction/loss landscape 3D viz, weight update analyzer (SVD/LoRA), token space geometry, layer norm/curse of depth, induction head tracker, dynamic parameter freeze manager
- **`system-design/19-plugin-system.md`** — Created. 6 sub-components: BasePlugin interface (10 hooks), plugin isolation (_safe_invoke), plugin registry, paper plugin template scaffold, UI integration, 6-type plugin taxonomy

### Key Decisions Made This Session
- **Scope expanded**: framework is now training + inference interpretability (not just training)
- **18 modules** (was 9): new modules cover inference, eval/benchmarks, prompt engineering, red-teaming, session management, resource management, novel research analysis, community plugins, RepE
- **Desktop first**: Pywebview recommended as desktop shell (over Electron/Tauri)
- **Headless operation**: tmux sessions — training never depends on UI being open
- **3-tier UI**: Clean (minimal) / Moderate (multi-tab) / Advanced (max info) — all accessible
- **Color meters**: every metric gets a color health indicator (white→green→yellow→orange→red)
- **Intervention invariant extended**: pause also requires checkpoint (not just weight edits)
- **Plugin safety**: same hook-safety pattern as core (silent failure, auto-disable after error threshold)

---

## Session: 2026-03-02 (system-design files 14–19)

### Context
Created six new detailed system-design specification files (`14-inference-interp.md` through `19-plugin-system.md`) in `system-design/`. These are standalone module specs modeled on the style of the existing files in that directory (header block, purpose section, sub-components with API sketches and config YAML, data flow ASCII diagram, storage budget table, open questions). The module numbering and content align with Modules 10–17 as defined in `INTERP_TOOL_SPEC.md`, renumbered to 14–19 to fit the system-design file series.

### Files Read
- `system-design/01-training-dynamics.md` — Primary style reference: header format, sub-component numbering convention, API sketch code blocks, table structure, storage budget format, open questions list
- `system-design/06-intervention-system.md` — Style reference for intervention-type modules; use of action tables, JSON log format, safety constraint tables
- `system-design/03-feature-discovery.md` — Style reference for data model sections, timeline format, cross-checkpoint matching logic
- `system-design/02-llm-judge.md` — Style reference for multi-table modules, integration points section, performance requirements table
- `system-design/05-storage-logging.md` — Style reference for tier diagrams, retention policy, pluggable backend comparison tables
- `updates.md` — Read to find the correct insertion point for this session entry

### Files Created / Edited
- `system-design/14-inference-interp.md` — **Created.** 7 sub-components: (14.1) On-Demand Logit/Tuned Lens with three modes (logit_lens, tuned_lens, diff_lens) and first-commit-layer metric; (14.2) Activation Patching at Inference with 5 granularity levels, clean/corrupted protocol, and JSON output format; (14.3) Attention Pattern Analyzer with 8-type head taxonomy and rollout support; (14.4) Token Log-Probability Analyzer with surprisal, entropy, rank, KL divergence per (token, layer); (14.5) Inference Steering with 4 steering methods and safety coefficient bounds; (14.6) Circuit Attribution via attribution patching (gradient × activation delta, single backward pass); (14.7) Checkpoint-Linked Inference for temporal comparison across checkpoints. Includes ASCII data flow, storage budget table (summarized vs. raw modes), 7 open questions.
- `system-design/15-evaluation-benchmarking.md` — **Created.** 7 sub-components: (15.1) Benchmark Registry with 10 built-in benchmarks (MMLU, GSM8K, HumanEval, ARC, MATH, BBH, TruthfulQA, HellaSwag, WinoGrande, BoolQ) and YAML config; (15.2) LLM-as-Judge Evaluator delegating to §02 with per-benchmark rubrics (truthfulqa_rubric.yaml, coding_rubric.yaml); (15.3) Symbolic Evaluator with 7 metrics (exact_match, accuracy, F1, BLEU, ROUGE, pass@k, perplexity) and normalization pipeline; (15.4) Ground Truth Comparator for 7 structured output types; (15.5) Dataset Split Geometry with 6 metrics (centroid_distance, linear_separability, MMD, Fréchet, intra-split variance, OOD score); (15.6) Evaluation Scheduler with 7 trigger types and full YAML config; (15.7) Leaderboard View with EvaluationRecord and LeaderboardEntry dataclasses. Includes ASCII data flow, storage budget table, 7 open questions.
- `system-design/16-prompt-engineering.md` — **Created.** 7 sub-components: (16.1) Frontier Prompt Library with 6 model families, domain taxonomy, and YAML entry schema; (16.2) Prompt Optimizer with 5 methods (APE, EvoPrompt, BO, ProTeGi, soft_prompt) and detailed optimization loop; (16.3) Template Library with YAML template format, variable slots, Jinja2-style rendering, and template inheritance; (16.4) Prompt A/B Tester with Mann-Whitney U + bootstrap CI statistical testing and JSON output; (16.5) Representation Impact Analyzer with 6 metrics (centroid_distance, CKA, PCA overlap, linear_separability, attention_entropy_delta, logit_diff); (16.6) AI-Generated Template Formatter with 8 chat format converters (chatml, llama3, alpaca, gemma, mistral, phi3, zephyr, raw); (16.7) Prompt History with PostgreSQL schema and version control API. Includes ASCII data flow, storage budget table, 7 open questions.
- `system-design/17-session-manager.md` — **Created.** 7 sub-components: (17.1) tmux Integration with libtmux, 3-pane session layout, and reconnect protocol; (17.2) Training Controls with 6 controls (PLAY, PAUSE safe, PAUSE force, END, RESTART, KILL) and detailed safe/force pause protocols; (17.3) Session State Machine with full ASCII state diagram (IDLE → RUNNING → PAUSING → PAUSED → RESUMING, ENDED, FAILED, EVALUATING); (17.4) Post-Pause Workflow with module availability table and resume safety check; (17.5) Multi-Session Orchestration with experiment grid UI mockup, sweep launcher, and resource allocation; (17.6) Session Persistence with per-data-type backend table (PostgreSQL, Redis, DuckDB) and reconnect protocol; (17.7) Distributed Support with mode table (single GPU, DDP, FSDP, multi-node, Kubernetes), pause synchronization across ranks, and Kubernetes YAML config. Includes full session config YAML, ASCII data flow, 7 open questions.
- `system-design/18-novel-analysis.md` — **Created.** 6 sub-components: (18.1) Gradient Direction & Loss Landscape Visualizer with Hutchinson trace estimator formula, PCA trajectory, Three.js 3D plot, signal table, and YAML config; (18.2) Weight Update Analyzer with SVD decomposition formulas, LoRA delta support, metrics table, and WeightUpdateMetrics dataclass; (18.3) Token Space Geometry Analyzer with per-token-per-layer metrics, inter-split distributional shift metrics (Fréchet, MMD, centroid, linear separability), and Mahalanobis OOD detection code; (18.4) Layer Norm / Curse of Depth Analyzer with bypass algorithm, 5-metric table, redundant layer alert table, and LayerNormStats dataclass; (18.5) Induction Head & Attention Pattern Analyzer with Olsson et al. detection algorithm, 9-type head taxonomy, formation timeline, named head library, and AttentionHeadProfile dataclass; (18.6) Dynamic Parameter Freeze Manager with 5 freeze target types, YAML freeze schedule, gradient leakage detection, impact analysis, UI toggle, and FreezeEvent dataclass. Includes ASCII data flow, storage budget table, 8 open questions.
- `system-design/19-plugin-system.md` — **Created.** 6 sub-components: (19.1) BasePlugin Interface with full abstract base class (10 optional hooks), PluginContext read-only dataclass with write API, and PluginUISpec dataclass; (19.2) Plugin Isolation with _safe_invoke wrapper, error limit disabling, and 5-constraint isolation table; (19.3) Plugin Registry with entry_point discovery, file-based discovery, remote catalog CLI commands, and remote catalog YAML schema; (19.4) Paper Plugin Template with full scaffold including REPRODUCIBILITY block; (19.5) UI Integration with dashboard layout ASCII, built-in panel types, and custom React component via module federation; (19.6) Plugin Types with 6-type table (Analysis, Visualization, Intervention, Judge, Paper, Connector). Includes full plugin YAML config, ASCII data flow, storage budget table, 7 open questions.

### Key Decisions Made This Session
- Files 14–19 follow the exact style of the existing system-design series: numbered sub-components (e.g., 14.1, 14.2), API sketches as Python code blocks, config as YAML code blocks, signal/alert tables, dataclass definitions, ASCII data flow, storage budget table, and open questions checklist.
- Module 14 (Inference Interp) uses attribution patching as the default circuit attribution method because it requires only a single backward pass, scaling to all components simultaneously — unlike activation patching which requires one forward pass per component.
- Module 17 (Session Manager) enforces the checkpoint-before-pause invariant via two separate pause modes (safe = wait for boundary; force = save immediately) rather than a single hard stop. This mirrors the invariant already stated in CLAUDE.md.
- Module 19 (Plugin System) enforces hook-safety via `_safe_invoke` wrapping with a watchdog timeout, matching the core framework invariant that hook failures never crash training. Plugins are disabled after exceeding a configurable error count.
- All six files are cross-linked via the Dependencies / Consumed-by header block, consistent with the existing files in the series.

---

## Session: 2026-03-02 (system-design file updates)

### Context
Updated three files in `system-design/` to reflect the expanded scope of the framework: training AND inference interpretability, plus new modules for evaluation, prompt engineering, red-teaming, session management, resource management, and a community plugin system. Changes were driven by the feature notes that had already been appended to `INTERP_TOOL_SPEC.md` and `interp-analysis-tool.md` in prior sessions, bringing the overview, roadmap, and tech stack docs into alignment with those specs.

### Files Read
- `system-design/00-overview.md` — Read in full (346 lines) to understand existing structure: Vision, Core Philosophy table, Key Differentiators table, Architecture diagram (6-layer ASCII), Section Summaries §01–§13, Minimal Example, Progress Tracker (Phases 1–7), Design Docs & GUI table, Milestone Status table, Open Questions list
- `system-design/12-roadmap.md` — Read in full (196 lines) to understand Phase Overview table, Phases 1–7 with Deliverables + Validation Criteria subsections, Cross-Phase Milestones table, Open Questions list
- `system-design/13-tech-stack.md` — Read in full (201 lines) to understand Stack Selector table, Stacks 1–7 with component tables and toml dependency blocks, Common Core Dependencies block, LLM Judge Provider table, Open Questions list

### Files Created / Edited
- `system-design/00-overview.md` — **Edited** extensively:
  - Updated status line from Draft v0.1 to Draft v0.2, last updated date to 2026-03-02, section count from 13 to 19
  - **Vision section**: expanded to state scope is "training AND inference interpretability"; added inference sentence to closing paragraph
  - **Core Philosophy table**: added three new rows: Headless-capable (tmux/server operation), Dual-mode (training + inference), UI-tiered (Clean/Moderate/Advanced complexity tiers)
  - **Key Differentiators table**: added 8 new rows covering inference interpretability, evaluation/benchmarking, prompt engineering, red-teaming, training session manager, system resource management, community plugin marketplace, RepE suite
  - **Architecture diagram**: expanded from 6-layer to 9-layer ASCII diagram; updated header to show both training and inference; added Layer 2 now lists InferenceInterp/RepE/Novel Analysis; added Layer 7 (Evaluation & Benchmarking), Layer 8 (Session Manager), Layer 9 (Plugin System)
  - **Section Summaries**: updated §12 (roadmap now 10 phases, 18 months, v2.0 milestone) and §13 (now 9 stacks, desktop shell comparison); added new summaries §14–§19 covering Inference Interpretability, Evaluation & Benchmarking, Prompt Engineering Platform, Red-Teaming & Adversarial Analysis, Training Session Manager, System Resource Manager
  - **Minimal Example**: updated import list to include RepEProbe, BenchmarkRunner; added SessionManager usage; added InferenceInterp usage after training loop
  - **Progress Tracker**: added Phase 8 (Extended Analysis Modules), Phase 9 (Platform Features), Phase 10 (Community & Ecosystem) with task checklists
  - **Milestone Status table**: added v2.0 row at End of Phase 10
  - **Open Questions**: added 4 new questions: headless mode API, tmux on Windows, desktop app shell selection, UI tier persistence mechanism

- `system-design/12-roadmap.md` — **Edited**:
  - **Phase Overview table**: added rows for Phase 8 (Months 10–12), Phase 9 (Months 13–15), Phase 10 (Months 16–18)
  - **Phase 8 — Extended Analysis Modules**: added full section with Deliverables (novel analysis suite, inference interp suite, RepE suite, desktop app shell, 3-tier UI) and Validation Criteria
  - **Phase 9 — Platform Features**: added full section with Deliverables (evaluation/benchmarking, prompt engineering, red-teaming, training session manager, system resource manager) and Validation Criteria
  - **Phase 10 — Community & Ecosystem**: added full section with Deliverables (plugin SDK, marketplace, 10+ paper templates, PyPI v2.0, docs, contribution guide) and Validation Criteria
  - **Cross-Phase Milestones table**: added v2.0 release row at End of Phase 10

- `system-design/13-tech-stack.md` — **Edited**:
  - **Stack Selector table**: added rows for Stack 8 (Desktop application) and Stack 9 (Headless/Server/HPC)
  - **Stack 8 — Desktop Application**: added full section with component table (Pywebview shell, FastAPI backend, React frontend, localhost IPC, PyInstaller packaging) and toml dependency block
  - **Stack 9 — Headless/Server/HPC**: added full section with component table (tmux + libtmux, Kubernetes Python client, FastAPI REST, DuckDB, Slack/email webhooks) and toml dependency block
  - **Common Core Dependencies**: added `pyHessian>=1.0` to causal analysis block; added five new sections: `[desktop]` (pywebview), `[session_management]` (libtmux, kubernetes), `[evaluation]` (lm-eval), `[hardware]` (pynvml, psutil), `[training_efficiency]` (unsloth)
  - **LLM Judge Provider table**: added trakio as a provider option (experiment tracker with built-in LLM annotation)
  - **Desktop App Shell Comparison table**: added new table comparing Pywebview (recommended), Electron, and Tauri across Pros/Cons/Recommendation
  - **Open Questions**: added two new questions: desktop app shell lock-in timing; TUI as intermediate between GUI and headless

### Key Decisions Made This Session
- The overview, roadmap, and tech stack docs now fully reflect the 10-phase, 18-month plan and 19-module scope already specified in `INTERP_TOOL_SPEC.md` and `interp-analysis-tool.md`
- Pywebview is the recommended desktop shell over Electron and Tauri — Python-native, no Node.js dependency, works with PyInstaller
- Stack 9 (headless) explicitly lists no UI dependencies — all operations must run without any display, with alerts via push webhooks
- The three new Core Philosophy rows (Headless-capable, Dual-mode, UI-tiered) are now canonical stable decisions, consistent with the framework invariants in `CLAUDE.md`
- v2.0 is the new top-level milestone target, with the 7-phase v1.0 plan preserved intact

---

## Session: 2026-03-02 (INTERP_TOOL_SPEC append)

### Context
Appended nine new module specifications (Modules 10–18) to `INTERP_TOOL_SPEC.md`. This file previously contained the backend/framework spec for the original nine modules and ended at line 851. The task required reading the existing file to match style, then appending complete, detailed specs for all nine new modules plus an updated roadmap (Phases 5–10) and an expanded Open Questions table.

### Files Read
- `INTERP_TOOL_SPEC.md` — Read lines 750–851 to find the exact ending and the closing note to replace; read lines 1–200 to understand module heading style, YAML config block format, Python dataclass schema conventions, table formatting, and API sketch patterns used in the existing nine modules.

### Files Created / Edited
- `INTERP_TOOL_SPEC.md` — **Appended** Modules 10–18 after line 850 (replacing only the final closing note, which was moved to the very end). File grew from 851 lines to 2223 lines. All existing content preserved intact.
  - **Module 10 — Inference Interpretability Suite**: on-demand logit/tuned lens, activation patching (clean/corrupt protocol), attention pattern extraction (`AttentionSnapshot` dataclass), token-level log-probability and surprisal analysis, inference-time steering via residual stream hooks, circuit identification via attribution patching at inference; integration table (TransformerLens, nnsight); `tracker.query.run_inference_interp()` API sketch.
  - **Module 11 — Evaluation & Benchmarking System**: LLM-as-judge (delegates to Module 2), symbolic/rule-based metrics (exact match, F1, BLEU, ROUGE, pass@k), ground truth comparison, calibration (ECE); benchmark registry table (MMLU, GSM8K, HumanEval, HellaSwag, TruthfulQA, MATH, BoolQ, WinoGrande, ARC-Challenge, Custom); dataset split representation geometry; evaluation scheduling table; `EvaluationResult` and `EvaluationLeaderboard` dataclasses; YAML config block.
  - **Module 12 — Prompt Engineering Platform**: gradient-free optimization (BO, EvoPrompt, APE) and soft prompt tuning; frontier system prompt library (Claude, GPT-4, Gemini, Llama, Mistral) with metadata schema; AI-generated template generation; parameterized template library with YAML spec; prompt A/B testing with Mann-Whitney U / bootstrap CI; prompt-to-representation analysis (centroid distance, CKA, PCA projection, linear separability); prompt versioning in PostgreSQL.
  - **Module 13 — Red-Teaming & Adversarial Analysis**: jailbreak library organized by 8 technique categories; `JailbreakAttempt` dataclass; red-team campaign runner (per-checkpoint, event-driven); safety regression detection with configurable `δ` threshold; SAE + linear probe correlation for jailbreak vulnerability; `RedTeamResult` and `RedTeamSummary` dataclasses; YAML config; auto-pause integration with Module 6.
  - **Module 14 — Training Session Manager**: tmux integration with `libtmux`; six training controls (PLAY, PAUSE safe, PAUSE force, END, RESTART, KILL); full state machine diagram (IDLE → RUNNING → PAUSING → PAUSED → RESUMING → ENDED / FAILED); post-pause workflow (all analysis modules available while paused); multi-session orchestration; session persistence via PostgreSQL + Redis pub/sub reconnect; DDP/FSDP/Kubernetes distributed support; YAML config.
  - **Module 15 — System Resource Manager**: `HardwareProfile` and `HardwareSnapshot`/`GPUMetrics` dataclasses; optimal model selector with VRAM budget logic and example output; hyperparameter recommendation table (batch size, gradient accum, LR scaling, mixed precision); live GPU telemetry via pynvml (utilization, VRAM, temperature, power draw, clocks); Unsloth auto-trigger and optimizations list; W&B hardware push; model cache management; training time ETA and cloud cost estimator.
  - **Module 16 — Novel Research Analysis Suite**: six sub-modules: (16.1) Gradient Direction & Loss Landscape Visualizer with Hutchinson trace and sharpness estimation + YAML config; (16.2) Weight Update Analyzer with SVD, effective rank, spectral norm, `WeightUpdateMetrics` dataclass, optimizer comparison mode; (16.3) Token Space Geometry Analyzer with surprisal, OOD Mahalanobis detection, inter-split geometry metrics (centroid, MMD, linear separability), manifold analysis; (16.4) Layer Norm / Curse of Depth Analyzer with SNR tracking, early-exit depth efficiency score, `LayerNormStats` dataclass; (16.5) Induction Head & Attention Pattern Analyzer with detection algorithm (Olsson et al.), induction/previous-token scores, head taxonomy, evolution timeline, named head library, `AttentionHeadProfile` dataclass; (16.6) Parameter Freeze Manager with freeze targets (layer/module/type/LoRA), freeze schedule YAML, leakage detection, gradient impact analysis, UI toggle, `FreezeEvent` dataclass.
  - **Module 17 — Community Plugin System**: `BasePlugin` abstract class with `on_step`, `on_checkpoint`, `on_inference`, `on_alert`, `render_ui` hooks; `PluginContext` read-only interface; plugin isolation (try/except, memory budget); local file and Python entry_point discovery; remote plugin catalog with CLI commands; paper plugin template scaffold; plugin type taxonomy (Analysis, Visualization, Intervention, Judge); YAML config with per-plugin settings.
  - **Module 18 — Representation Engineering (RepE) Suite**: contrastive pair direction extraction (mean diff / PCA / OLS), built-in concept pairs (honest/deceptive, happy/sad, etc.); YAML concept spec; `ConceptDirection` dataclass with separability/linearity/generalization metrics; steering API (`tracker.repe.steer()`); direction quality metrics table; linear probes (logistic regression, cross-validated); non-linear MLP probes; SAE-backed probes (feature-sparse probe interpretation); TCAV integration via Captum; concept library in PostgreSQL with cross-experiment reuse; causal effect measurement (suppression/amplification).
  - **Updated Tech Stack table**: 12 new rows covering TransformerLens, nnsight, lm-evaluation-harness, BoTorch/EvoPrompt, pynvml/psutil, unsloth, libtmux, kubernetes Python client, Captum TCAV, scikit-learn OOD, PyHessian, and importlib.metadata plugin discovery.
  - **Section 10 — Implementation Roadmap (Updated)**: re-states Phases 1–4 from original spec, then adds Phases 5–10 covering the new modules in order.
  - **Section 11 — Open Questions (Updated)**: re-states original 8 questions, adds 6 new questions (9–14) covering streaming inference interp, prompt library ownership, red-team opt-in, tmux in containers, plugin sandbox depth, and RepE auto-extraction cadence.

### Key Decisions Made This Session
- The spec explicitly positions the framework as covering BOTH training and inference interpretability — Module 10 makes inference a first-class citizen of the same hook infrastructure.
- Evaluation (Module 11) integrates with the existing LLM Judge (Module 2) via benchmark-specific prompts — not a separate judge path.
- Red-teaming (Module 13) is mechanistically linked to Module 3 (SAE) and Module 18 (RepE probes) — jailbreak vulnerability has a feature-level explanation.
- Training Session Manager (Module 14) enforces the checkpoint-before-pause invariant already stated in the Core Framework Invariants.
- Plugin system (Module 17) enforces the hook-safety invariant — plugin crashes are silently swallowed, identical to native hook failure behavior.
- Roadmap extends to Phase 10 with a public beta release milestone; new modules are staged across Phases 5–10 to avoid front-loading complexity.

---

## Session: 2026-03-02

### Context
Extended the framework specification by appending nine new module sections (modules 10–18) to `interp-analysis-tool.md`. These modules were derived from feature notes in `modification.md` and cover: inference-time interpretability, evaluation/benchmarking, prompt engineering, red-teaming, training session management, system resource management, novel research analysis tools, community plugins, and a dedicated RepE suite.

### Files Read
- `interp-analysis-tool.md` — Read the final ~70 lines (lines 1820–1886) to confirm the exact ending point and the last sentence before the append location; also read lines 1–80 and 300–400 to verify section heading style (`### **N. MODULE NAME**`) and the format of purpose/capabilities/novel-contributions subsections
- `modification.md` — Read in full (159 lines) to extract all feature notes, module ideas, and design modifications requested: tmux sessions, training pause/play controls, red-teaming during training, benchmark evaluation, prompt optimization, frontier system prompts, resource monitoring, unsloth, HuggingFace Hub download, gradient direction 3D viz, weight update analyzer, token space geometry, layer norm / curse of depth, induction head tracking, parameter freeze manager, community plugin system, RepE tools, steering, SAE/linear probes, and more
- `updates.md` — Read to understand the established session-log format before appending this entry

### Files Created / Edited
- `interp-analysis-tool.md` — **Appended** nine complete new sections (modules 10–18) after line 1884 (end of existing content). No existing content was modified. Total file grew from 1886 lines to 2471 lines.
  - **Module 10 — Inference Interpretability Suite**: logit lens / tuned lens at inference, attention visualization, activation patching / causal tracing, token-level log-prob analysis, steering vectors, RepE tools, circuit identification at inference; integration with TransformerLens and nnsight
  - **Module 11 — Evaluation & Benchmarking System**: LLM-as-a-judge (extended), symbolic / rule-based evaluators, ground truth comparison, standard benchmark suites (MMLU, GSM8K, HumanEval, etc.), custom dataset evaluation, evaluation at training checkpoints, leaderboard dashboard
  - **Module 12 — Prompt Engineering Platform**: automated prompt optimization (APE / ProTeGi), frontier system prompts library, AI-generated model-agnostic template formatting, template library with variable slots, prompt A/B testing, prompt-to-internal-representation analysis
  - **Module 13 — Red-Teaming & Adversarial Analysis**: jailbreak library organized by technique, red-teaming during training at checkpoints, SAE + probe integration for mechanistic jailbreak analysis, automated red-team campaigns, jailbreak success/failure timeline, safety regression detection and alerts
  - **Module 14 — Training Session Manager**: tmux session integration for headless training, PAUSE (safe + force) / PLAY / END / RESTART controls with checkpoint safety, post-pause exploration mode (run all evals/interventions on paused model), multiple concurrent sessions, session persistence in PostgreSQL, Kubernetes / multi-node support, training state machine
  - **Module 15 — System Resource Manager**: hardware capacity detection, optimal model selection for available VRAM, hyperparameter recommendations based on compute, single/multi-GPU/multi-node/CPU tracking, live GPU dashboard (utilization, VRAM, temperature, power), W&B / trakio integration, unsloth memory-efficient training integration, HuggingFace Hub model download, training time estimation
  - **Module 16 — Novel Analysis Modules (Research Tools)**: six sub-modules: (a) gradient direction / loss landscape 3D visualization, (b) weight update analyzer with SVD decomposition and LoRA delta extraction, (c) token space geometry analyzer with inter-split distributional shift, (d) layer norm / curse of depth analysis, (e) induction head formation tracking and attention pattern taxonomy, (f) dynamic parameter freeze manager with impact analysis
  - **Module 17 — Community Plugin System**: standard plugin interface (setup / on_step / on_checkpoint / analyze / render), paper implementation plugins, local + remote plugin registry, plugin isolation via subprocesses, community marketplace / catalog
  - **Module 18 — Representation Engineering (RepE) Suite**: representation reading (mean diff / PCA / logistic probe direction), representation writing / steering, residual stream decomposition and logit attribution, hidden activation analysis and intervention, linear and non-linear probes, SAE-based probes, TCAV / CAV; integration with TransformerLens, Captum, nnsight, SAELens

### Key Decisions Made This Session
- Modules 10–18 extend the framework into four new domains: inference-time interpretability (Module 10), evaluation infrastructure (Module 11), prompt + adversarial tooling (Modules 12–13), and operational / research tooling (Modules 14–18)
- Training Session Manager (Module 14) adopts tmux as the session persistence mechanism — aligns with the principle that training must survive UI restarts and be reconnectable at any time
- Post-pause exploration mode (Module 14) makes every training pause a full interpretability session without additional setup
- Red-teaming (Module 13) is first-class and training-integrated, not a deployment-only concern — mechanistically linked to SAE and probe analysis when a jailbreak succeeds
- Plugin isolation model (Module 17) enforces the hook-safety invariant: plugin crashes cannot affect the training loop
- RepE suite (Module 18) treats SAE-based probes as the bridge between representation engineering and mechanistic interpretability

---

## Session: 2026-02-28

### Context
Initial design session for the ProceduralInterp mechanistic interpretability IDE.
No code exists yet — this was a pure design and specification phase.

### Files Read
- `design1.md` — Aesthetic blueprint fusing Anthropic warmth, brutalist grid, and holographic 3D cascade panels
- `design2.md` — Detailed CSS/component-level breakdown of the same aesthetic (frosted glass panels, wireframe globes, hand-drawn annotation elements)
- `gui.md` — Full UI/UX architecture: three-tier layout, five main canvas views, WandB-style dashboard, intervention system, adaptive complexity, performance strategy
- `interp-analysis-tool.md` — Comprehensive analysis of existing interpretability tools + specification of 9 novel framework modules that fill gaps in the current tooling landscape

### Files Created

#### `REQUIREMENTS_SPEC.md`
**Purpose:** Combined UI/UX + full-stack requirements and specification report synthesizing all four design documents.

**Covers:**
- Design philosophy (three aesthetic influences + UX principles)
- 13 functional requirement modules (model architecture viz, training dynamics tracker, live dashboard, intervention system, analysis tools, pattern discovery, experiment comparison, smart alerts, conversational assistant, adaptive UI, collaboration, export)
- Non-functional requirements (performance tiers at 10 Hz / 1 Hz / 0.1 Hz, scalability, reliability, accessibility, platform targets)
- Full visual design spec (color palette, typography, layout grid, three-column layout, cascade panel spec, brutalist gauge spec, motion rules)
- Tech stack with rationale (React 19, TypeScript, Three.js, D3.js, Canvas API, Zustand, FastAPI, PyTorch hooks, Celery/Redis, PostgreSQL, DuckDB, Claude API)
- TypeScript data models and WebSocket protocol
- 4-phase implementation roadmap (9 months)
- Critical success criteria and failure modes to avoid
- 5 open questions

#### `INTERP_TOOL_SPEC.md`
**Purpose:** Deep requirements specification for the backend interpretability framework (the analysis engine behind the UI).

**Covers:**
- Gap analysis vs. all existing tools (15-row comparison table)
- Full system architecture diagram (hook layer → modules → event bus → storage → API)
- 9 module specs with detailed requirements, config schemas, and data contracts:
  1. **Training Dynamics Tracker** — entropy evolution, logit lens during training, unembedded space analysis (rank/isotropy/sparsity), gradient flow, checkpoint diffing
  2. **LLM Judge System** — trigger modes, built-in rubrics, custom YAML criteria, multi-judge consensus, `JudgeVerdict` typed schema, RL policy evaluation
  3. **Procedural Feature Discovery** — temporal multi-checkpoint SAE training, feature lifecycle (born/split/merge/death), circuit formation detection, neuron polysemanticity tracking
  4. **Cross-Architecture Compatibility** — auto-discovery, adapters for Transformer/CNN/RNN/MoE/Custom, training algorithm adapters (PPO, DPO, HF Trainer, Lightning)
  5. **Memory-Efficient Logging** — hot/warm/cold tier hierarchy, differential compression, adaptive turbulence-based frequency scaling
  6. **Real-Time Intervention System** — circuit breakers table, all manual actions, checkpoint-before-action invariant, prediction engine, dynamic regularization, safety steering
  7. **Comparative Run Analysis** — multi-run dashboards, HP impact analysis, ablation study support
  8. **Unified Python API** — minimal integration (one `tracker.step()` line), full query interface, framework integrations
  9. **Explainability Export** — report types, W&B/MLflow/TensorBoard adapters
- Integration map for all existing tools (TransformerLens, nnsight, Captum, SAELens, Logit Lens, Tuned Lens, Patchscopes, Circuitsvis, BertViz, Activation Patching, Attribution Patching, Causal Scrubbing, N2G, SHAP)
- Full Python dataclass schema for all core entities
- Storage schema (PostgreSQL + DuckDB + filesystem layout)
- Non-functional requirements (performance targets, memory efficiency, reliability invariants, extensibility rules)
- Tech stack table (Python 3.11+, FastAPI, Celery/Redis, PostgreSQL, DuckDB, PyTorch hooks, TransformerLens, Captum, SAELens, Claude API)
- 26-week phased implementation roadmap
- 8 open architecture questions with decision owners

### Key Decisions Made This Session
- **Aesthetic:** warm archival off-white (`#FAF9F5`) + deep charcoal (`#141413`) + earthy terracotta (`#C25934`) accent — no pure dark mode, no pure white
- **Typography:** Lora (serif) for headers/reports + JetBrains Mono for data/code
- **3D cascade:** Three.js for cascading frosted-glass layer panels (CSS 3D breaks at 12+ layers)
- **Live charts:** HTML Canvas not SVG (10 Hz update rate requirement)
- **State:** Zustand (lightweight, multi-experiment capable)
- **Backend language:** Python (keeps everything in ML ecosystem; native PyTorch hooks)
- **Time-series:** DuckDB embedded columnar DB (SQL interface, no separate service needed for small deployments)
- **Framework is an orchestrator:** does not replace TransformerLens/nnsight/Captum, calls them as analysis backends
- **Intervention invariant:** every real intervention saves a checkpoint before executing

---

*Add new sessions below this line, most recent at top.*

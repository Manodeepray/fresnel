# Agent (`fresnel/agent/`, `api/agent.py`, `ui/src/tabs/AgentTab.tsx`)

## What it is

A chat agent inside FRESNEL. You ask it something like "add a logit lens to this
graph and run 200 SFT steps", and it reads the palette, edits the graph,
launches the run and watches the metrics. It does all of this through **the same
surface you use**: graph JSON in the graph store, `compile`, `launch()`, the
control file, and the DuckDB metrics. Anything it does shows up on the Canvas,
Training and Runs tabs as if you had done it.

v0 is deliberately small: **one agent, no sub-agents, no MCP** (ROADMAP Phases
6–7). The loop runs inside the FRESNEL server. The model is any
OpenAI-compatible chat API: **OpenRouter, OpenAI, Azure OpenAI**, or a custom
base URL such as vLLM or Ollama.

## Why it exists

The thesis is accessibility. An agent that can only use the human surface can't
do anything you can't see or undo. The rule from CLAUDE.md: *no agent-only back
door*. That is why the tools wrap `GraphStore`, `launch` and `ControlFile`
rather than reaching into a training process.

## How it works

```
AgentTab ──POST /agent/sessions/{id}/messages──▶ api/agent.py ─thread─▶ Agent.send
   ▲                                                                    │
   └──── WS /ws/agent/{id} (polls <home>/agent/<id>.json) ◀── Session.save ◀┘
                                                          provider.complete ⇄ tools
```

### Tools: `fresnel/agent/tools.py`

- `@tool(name, description, risk, **props)` (`tools.py:109`) registers a function
  in `TOOLS` (`:91`). It builds the JSON schema from `props`; a prop name ending
  in `_` is optional. The function receives a `Workspace` (`:48`: home, db, and
  the `GraphStore`) plus the arguments.
- **Risk** decides approval: `read` (`list_node_types`, `list_graphs`,
  `read_graph`, `compile_graph`, `list_runs`, `run_status`, `run_metrics`,
  `run_logs`), `edit` (`edit_graph`), `act` (`launch_run`, `control_run`).
- `edit_graph` (`:424`) applies a list of ops through `apply_ops` (`:312`):
  `add_node`, `remove_node`, `set_param` (a `null` value resets to the
  default), `connect`, `disconnect`, `rename`. It saves the graph and returns
  the validation problems, so the model sees what it broke. A new id creates
  a new graph; `copy_from` starts the new id as a copy of another graph.
- **Prechecks** (`PRECHECKS`, `:93`): an approval-gated tool can register a
  dry run. `edit_graph`'s is `_edited` (`:384`), which builds the edited graph
  without saving. If the dry run fails (an unknown node id, say), the error goes
  straight back to the model and you are never asked to approve a call that can
  only fail.
- `control_run` (`:467`) writes the control file; `pause` is `PAUSE_SAFE`, so
  it checkpoints first, as every intervention does.
- Results are JSON, truncated to 12 000 chars by `result_text` (`:481`).
- `GraphStore` moved from `api/store.py` to `fresnel/runtime/graphstore.py` so
  that the library-level tools can use it without importing the API layer.

### Autonomy: `fresnel/agent/loop.py`

| level | read tools | edit tools | act tools |
|---|---|---|---|
| `suggest` | run | not offered | not offered |
| `ask` (default) | run | wait for approval | wait for approval |
| `auto` | run | run | wait for approval |

`needs_approval` (`loop.py:183`) and `tools_for` (`:191`) implement this table;
`usable` (`:200`) also drops tools the session's profile does not allow.
Launching, pausing and stopping always ask in v0.

### The loop: `Agent` (`loop.py:206`)

- `send` (`:230`) appends the user message, with `[canvas: graph_id=…]` when
  the tab passes the graph on the canvas. The first message also gets the
  system prompt of the session's profile (`profiles.py`, below). Then it calls `_drive`.
- `_drive` (`:320`) repeats until done or `MAX_STEPS` (24, `:53`): drain the
  queue of pending tool calls (`_drain`, `:353`, which runs prechecks first), ask the model (`_complete`),
  and queue any tool calls it returns. A call that needs approval stops the
  loop with status `waiting`.
- `resolve` (`:251`) answers the waiting call. Approve runs it. Reject sends
  the model "rejected by the user" plus your note. Then the loop continues.
- Failures inside a tool become an error result for the model, not a crash. A
  provider failure (bad key, network) sets the session status to `error` with
  an error event.
- `configure` (`:279`) changes autonomy, provider or model for the next turn.

### Sessions

`Session` (`loop.py:67`) is one JSON file at `<FRESNEL_HOME>/agent/<id>.json`,
written atomically by `SessionStore` (`:123`). It holds the OpenAI-format
`messages`, a UI timeline of `events` (user, assistant, tool_call, tool_result,
approval, error, info), the `queue` of pending calls, `status`
(idle | running | waiting | error), autonomy, provider, model and `profile`
(fixed at creation).

### Profiles: `fresnel/agent/profiles.py`

One loop, different jobs. A `Profile` (`profiles.py:75`) is a role line + the
tools it may use + the skills listed in its prompt. Its `system_prompt`
(`:90`) is `BASE_PROMPT` (`:22`: how FRESNEL works, how to work) + "Your role"
+ the skill catalog. Built in (`:107`–`:142`):

| profile | tools | for |
|---|---|---|
| `general` | all | build, train, watch, evaluate, inspect, add datasets/nodes |
| `inspect` | read-only + `inspect_*` + `write_node` | explain a checkpoint; add a missing analysis as a plugin |
| `planner` | read-only | write a numbered experiment plan; changes nothing |
| `weight-space` | read-only + `inspect_*` + `weight_edit_template`, `run_weight_edit` (act), `list/read/compare_weight_edit` + `write_node` | change a model by writing and iterating edit programs, judged on held-out data (skill `weight-edit`, `weight-space.md`). The Weight-space tab's "ask the agent" opens a session with this profile and a drafted request |

Autonomy still applies on top: a planner in `auto` still can't launch, since it
has no act tools. A new agent kind is one `register_profile(Profile(...))` call.

### Skills: `fresnel/agent/skills.py`, `fresnel/agent/skills/*.md`

A skill is a markdown playbook with `name` / `description` frontmatter
(`parse`, `skills.py:35`). Built-ins: `train-and-evaluate`, `build-graph`,
`inspect-checkpoint`, `add-dataset`, `add-model`, `write-node`. Files in `<home>/skills/`
add to or override them (`all_skills`, `:53`). Only the catalog goes in the
prompt (`catalog`, `:67`); the agent reads a body with `load_skill`, so ten
skills cost ten lines of prompt, not ten pages.

### Harness tools: `fresnel/agent/lab_tools.py`

Imported by `profiles.py`, they register into the same `TOOLS` table:

- **read:** `load_skill`, `read_node_source`, `list_checkpoints`,
  `evaluate_checkpoint` (`:91`, calls `runtime/evaluation.py`: val loss,
  held-out and train accuracy, sample answers), `inspect_lens` / `_attention` /
  `_patching` / `_direction` / `_weights` (trimmed: no raw matrices),
  `inspect_plugin` (`:195`), `list_datasets`, `list_models` (`:260`), `list_plugins`.
- **act (always ask):** `download_dataset` (`:240`, `runtime/datasets.py`: http(s)
  or `hf:<repo>[:<config>]` to `<home>/datasets/<name>.txt`, 50 MB cap; `hf:`
  needs `pip install datasets`) and `write_node` (`:290`, `runtime/plugins.install`;
  see `plugins.md`), and `download_model` (`:291`, `runtime/hfmodels.py`: a
  Hub repo to `<home>/models/<org>__<name>/`, `HF_TOKEN` from `.env`, size
  checked first; see `downloads.md`). All three have prechecks that fail bad arguments before you are
  asked to approve.

Checkpoint refs are always `run:<id>[/<tag>]`; raw paths are refused
(`runtime/checkpoints.py:59`).

### Providers: `fresnel/agent/providers.py`

- `load_env` (`:73`) reads `.env` from the repo root (python-dotenv).
- `configured` (`:151`) returns every provider whose settings are present, in
  the order openrouter, openai, azure, custom. `FRESNEL_AGENT_PROVIDER` picks
  the default; `FRESNEL_AGENT_MODEL` sets that provider's default model.
- `ProviderConfig` (`:96`) builds the URL and headers. Most providers use
  `{base}/chat/completions` with a Bearer key. Azure uses
  `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=…`
  with an `api-key` header, where the "model" is the deployment name.
- `list_models` (`:272`) fills the model picker. OpenRouter and OpenAI call
  `GET /models`. OpenRouter keeps only tool-capable models; OpenAI drops
  embedding, audio and image models. Azure lists the deployments named in
  `AZURE_OPENAI_DEPLOYMENTS`, because listing them from Azure needs management
  credentials.
- `OpenAICompatible` (`:297`) is the one client (httpx). `ScriptedProvider`
  (`:366`) replays canned replies for tests, so the test suite makes no network calls.
- `describe_config` (`:206`) is what the UI sees. **It never includes a key.**

### API: `api/agent.py`

A message or an approval starts the loop on a background thread and returns
`202`. A second request while it is working returns `409`. The WebSocket polls
the session file every 0.4 s and sends new events plus status, the same pattern
as `/ws/runs/{id}`. Endpoints are listed in `api.md`.

### UI: `ui/src/tabs/AgentTab.tsx`

- Session list (left), header with the **provider + model picker**
  (`ModelPicker`, `AgentTab.tsx:283`) and the autonomy toggle.
- The picker's model box is a searchable datalist filled from
  `GET /agent/models?provider=`; you can also type any model id.
- Timeline (`:361`): tool calls show their risk and arguments. `edit_graph`
  ops render one per line (`describeOp`, `:479`).
- The approval panel shows the pending call with approve, reject and a note.
- `mirrorToCanvas` (`:274`): after a successful `edit_graph` on the graph
  open on the canvas, the canvas reloads it, unless you have unsaved changes.
  Results link to "open on canvas" and, for a launch, "watch in Training".

## Tested against real models (2026-11-30)

- `openai/gpt-4o-mini` via OpenRouter: lists graphs, reads, copies, edits after
  one approval, and recovers from its own wrong guesses. Works.
- `meta-llama/llama-3.1-70b-instruct` via OpenRouter: answers in prose and
  writes tool calls out as text instead of calling them. Not usable; pick a
  model with reliable function calling (GPT-4o-mini or better, Claude, Gemini).
- Weak models guess node ids before reading the graph and may duplicate nodes
  that already exist (the SFT example already has a logit lens).

## Configure it

Copy `.env.example` to `.env` (gitignored), fill in one or more providers, and
restart the server. Install the extra: `pip install -e ".[agent]"` (httpx,
python-dotenv). Real model calls cost money; tests never make them.

### Azure variable names

`_azure_env` (`providers.py`) accepts the names the `openai` library's
`AzureOpenAI` client uses as well as FRESNEL's own (`AZURE_ALIASES`), matching
without regard to case or underscores: `AZURE_ENDPOINT`, `API_VERSION`,
`OPENAI_API_VERSION`, `AZURE_API_KEY`, `AZURE_DEPLOYMENT`, and more.
`_azure_base` keeps the endpoint as given (internal gateway hosts and path
prefixes included) and drops only a pasted `/openai/deployments/...` tail. If
no deployment is set, Azure is still offered, and the chat call asks for a
deployment name in the model box.

## How to rebuild it from scratch

1. Tools: a decorator registry of plain functions over `GraphStore`, `launch`,
   `ControlFile` and `Storage`. Test each tool directly.
2. One provider client for `/chat/completions` with `tools`, plus a scripted
   fake.
3. The loop: messages in, tool calls out, results back in, with a queue so a
   call can stop and wait for approval. Persist after every step.
4. API: start the loop on a thread; stream the session file over a WebSocket.
5. UI: timeline, approval panel, picker.

## How to extend it

- **New tool:** one `@tool(...)` function in `tools.py` (or `lab_tools.py`), with the right risk.
  Add its name to the profiles that should have it.
  It must go through a public FRESNEL function, never around it. Add a test in
  `tests/test_agent.py`.
- **New provider kind:** if it speaks the OpenAI chat API, add its env vars to
  `configured` and its URL/headers to `ProviderConfig`. If not, implement the
  `Provider` protocol (`providers.py:64`): `complete(messages, tools) -> Reply`.
- **New agent kind:** `register_profile(Profile(name, description, role, tools, skills))`.
  The UI picker lists it from `/agent/config`.
- **New skill:** drop `<home>/skills/<name>.md` with frontmatter; no restart needed.
- **Sub-agents / memory / MCP** (later phases): the tool registry is the shared surface;
  an MCP server would expose `TOOLS` as-is.

## Your notes

# The API (`api/`)

## What it is

A FastAPI app that lets the browser reach the library and the runtime. It
holds **no logic of its own**: each endpoint reads a run directory, a DuckDB
file, or calls one `fresnel` function. Two ways to start it:

- `fresnel serve`: `api/serve.py` mounts this app under `/api` and the built
  UI (`ui/dist`) at `/`, on one port. It is loopback-only by default, with a
  `Host` check against DNS rebinding. With `--host 0.0.0.0` a token is
  required (`TokenGate`: bearer header, cookie, or `?token=` once). See remote.md.
- `uvicorn api.main:app --reload --port 8000`: for UI development behind
  Vite's proxy.

CORS allows only the Vite dev origin (`localhost:5173`). The API can launch
Python, so `*` would let any web page you visit drive it from your browser.

## Why it is thin

The library must work without the UI; anything only the API could do would
break that. If an endpoint grows logic, move the logic into `fresnel/` and
call it (see `api/runs.py` → `fresnel/runtime/compare.py`).

## Endpoints

| Route | File | Reads / does |
|---|---|---|
| `GET /nodes` | `api/main.py:135` | registry palette (`fresnel.registry.palette`) |
| `GET/PUT/DELETE /graphs[/{id}]` | `api/main.py:149–177` | `GraphStore` (`fresnel/runtime/graphstore.py`): JSON files in `$FRESNEL_HOME/graphs/`, **plus the read-only examples** in `examples/graphs/` (listed as "example · …"; saving one writes your own copy, which then shadows it) |
| `POST /graphs/validate`, `/graphs/compile` | `:183`, `:191` | `validate`, `compile_graph` |
| `GET /runs`, `GET /runs/{id}` | `:207`, `:267` | `status.json` (+ reaps dead child processes) |
| `POST /runs` | `:225` | save graph → `launch()` |
| `POST /runs/preview` | `:246` | `prepare()` without starting; returns the script |
| `POST /runs/{id}/control` | `:278` | `ControlFile.send` → `{"status": "queued"}`; applied at the next step |
| `GET /runs/{id}/script`, `/graph`, `/logs` | `:293–314` | files in the run dir (eject = `script`) |
| `GET /runs/{id}/metrics` | `:333` | DuckDB series + latest + health `alerts` (`fresnel/runtime/health.py`) |
| `GET /runs/{id}/artifacts[/{step}]` | `:346`, `:357` | artifact index + `.npy` data (logit-lens grids) |
| `WS /ws/runs/{id}` | `:393` | every `STREAM_INTERVAL` (0.5 s): status + new metric points; `type: "end"` when terminal |
| `GET /runs/{id}/dataset`, `/samples` | `api/training.py:35`, `:43` | `artifacts/dataset.json`, `samples_<step>.json` (Training tab) |
| `GET /inspector/checkpoints` | `api/inspector.py:99` | every `*.pt` under the home, as `run:<id>/<tag>` refs |
| `POST /inspector/{lens,attention,patching,direction,weights}` | `api/inspector.py:136–199` | load checkpoint (cached) → `fresnel.inspector.*` |
| `GET /compare/runs`, `/compare/diff?ids=a,b` | `api/runs.py:20`, `:26` | `fresnel.runtime.compare` (Runs tab) |
| `PATCH /compare/runs/{id}/meta`, `DELETE /compare/runs/{id}` | `api/runs.py:44`, `:54` | `fresnel.runtime.meta`: tags/notes/archived; delete (409 while live) |
| `GET /system/devices` | `api/system.py:16` | `fresnel.models.list_devices`: the server's CPU/CUDA/MPS devices |
| `GET /agent/config` | `api/agent.py:89` | configured providers + default models (never keys), autonomy levels, profiles (+ their tools), skills, tool list |
| `GET /agent/models?provider=` | `api/agent.py:99` | model picker: provider's `/models` (OpenRouter/OpenAI) or Azure deployments from `.env`; 502 on provider error |
| `GET/POST /agent/sessions` | `api/agent.py:124`, `:136` | `SessionStore`: `<home>/agent/<id>.json`; create takes `{autonomy, provider, model, profile}` |
| `GET/PATCH/DELETE /agent/sessions/{id}` | `:128`, `:146`, `:133` | read (+`busy`); change autonomy/provider/model; delete (409 while working) |
| `POST /agent/sessions/{id}/messages`, `/approval` | `:172`, `:190` | start the loop on a thread → 202; 409 if busy/waiting; 503 if no provider |
| `GET /plugins`, `GET /plugins/template?name=`, `GET/DELETE /plugins/{name}`, `POST /plugins` | `api/plugins.py:37–70` | `fresnel.runtime.plugins`: list (with author), starter template, source + test, **install** (checked + tested out of process, author `user`), remove (`plugins.md`) |
| `GET /wsp/template`, `GET/POST /wsp/edits`, `GET/PATCH/DELETE /wsp/edits/{id}`, `POST /wsp/edits/{id}/compare` | `api/wsp.py` | `fresnel.runtime.wsp`: starter program, list attempts, **run an edit program** (out of process, budgeted, held-out scored; blocks until done), read (with program), keep (`accepted`) / `draft`, discard, base-vs-edited compare on a prompt (`weight-space.md`) |
| `WS /ws/agent/{id}?after=N` | `:200` | polls the session file every 0.4 s: new events + status (see `agent.md`) |

The UI's Vite dev server proxies `/api/*` → `:8000` with `ws: true`
(`ui/vite.config.ts`). Without `ws: true` the run WebSocket never connects,
the run panel shows "unknown", and the control buttons stay disabled. That was a real bug.

## How to rebuild it

1. `GET /nodes`, graph CRUD, compile: pure functions over JSON.
2. `POST /runs` + `GET /runs/{id}` + control: wrap `launch` / `ControlFile`.
3. Metrics over HTTP, then the WebSocket as a polling loop (no broker).
4. Each tab's endpoints in its own router file.

## How to extend it

A new tab's endpoints go in a new `api/<tab>.py` with an `APIRouter`, included
in `api/main.py` next to the others. Use a distinct prefix so paths cannot
collide with `/runs/{run_id}`. Add the matching client call in
`ui/src/api/client.ts` and types in `ui/src/api/types.ts`. Tests go in
`tests/test_api*.py` with FastAPI's `TestClient`.

## Your notes


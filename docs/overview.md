# Overview: how FRESNEL fits together

## What it is

A visual IDE for training and interpretability experiments. You wire nodes on a
canvas (dataset → model → trainer → observers), press run, watch it train, pause
it, open its checkpoints in the Inspector, and compare runs. Every graph
compiles to a plain Python script you can read and run without FRESNEL's UI.

## Why it is shaped this way

Interp research today is TransformerLens + custom hooks + ad-hoc plotting glued
together in a notebook. FRESNEL makes that something you can see and wire, while
**the library stays the product**: the canvas is one way to produce a script,
not a requirement for running one.

## The layers (strictly downward)

```
ui/            React tabs                       (talks HTTP/WS to api/)
api/           FastAPI, thin shell              (calls fresnel/)
fresnel/graph  graph JSON, validate, compile    (no torch)
fresnel/nodes  node declarations + registry     (no torch)
fresnel/runtime launch, control, events, storage (no torch)
fresnel/lib    the real code: models, training, interp (torch)
```

`lib/` imports nothing above it. `api/` holds no logic: if an endpoint grows
logic, it moves into `fresnel/` (example: the Runs tab's comparison lives in
`fresnel/runtime/compare.py`, and `api/runs.py` only wraps it).

The top-level modules `fresnel/{data,models,train,interp,logging,rewards,inspector}.py`
are a **façade**: they re-export from `fresnel/lib/`. Generated scripts call
`fresnel.train.sft(...)`, not `fresnel.lib.train.sft`, so internals can move
without breaking old scripts. `fresnel/__init__.py:30` (`_LAZY`) loads them on
first attribute access so `import fresnel` stays cheap (no torch).
`tests/test_contract.py` checks that every node's target resolves through it.

## The run path (the only execution path)

1. The Canvas holds a **graph**: JSON of nodes, params, and edges
   (`fresnel/graph/schema.py:130`).
2. **Run** → `POST /runs` → `fresnel/runtime/launch.py:75` `launch()`:
   validate → compile to `run.py` → write `graph.json` + `run.py` into
   `.fresnel/runs/<id>/` → `subprocess.Popen(..., start_new_session=True)`.
3. The script builds the dataset and model and calls a trainer
   (`fresnel/lib/train.py:50` `TrainLoop`). Each step it: polls the control
   file, runs the objective, dispatches observers, logs metrics, checkpoints.
4. The UI watches through the API: status from `status.json`, metrics from
   DuckDB, a WebSocket that polls both (`api/main.py`, `STREAM_INTERVAL`).
5. Pause/resume/stop write `control.json`; the loop applies them at the next
   step boundary, **checkpointing before pausing**.

There is no graph interpreter. UI runs and script runs are identical by
construction; **Eject** shows the `run.py` that ran.

## Node kinds

- `TransformNode`: called once, returns a value (dataset, model, reward).
- `ProcessNode`: long-lived, emits a step stream, accepts control (trainers).
  A graph has exactly one. Multi-stage pipelines (SFT → GRPO) are separate
  runs chained by checkpoint refs (`run:latest-sft`).
- `ObserverNode`: subscribes to the step stream (logit lens, loggers). Hook
  failures are swallowed and logged, so analysis never crashes training.

## Invariants

- Every intervention, including pause, checkpoints first.
- Hook/observer failures are silent by default.
- Headless is the default; the library works without the UI.
- CPU by default; `device: "auto" | "cpu" | "cuda"` everywhere (device.md).

## How to rebuild from scratch (order)

1. `graph/ports.py` + `nodes/base.py` + `registry.py`: the contract.
2. `graph/schema.py` + `validate.py` + `compile.py`: JSON → script.
3. `lib/`: a model, a dataset, a train loop that runs headless.
4. `runtime/control.py` + `launch.py`: run as a subprocess with a control file.
5. `runtime/storage.py` + observers: metrics into DuckDB.
6. `api/`, then `ui/` canvas, then the tabs.

Each step is testable on its own; `tests/` mirrors this order.

## Tests

`pytest` runs ~290 tests in a few seconds on CPU. `test_contract.py` checks
every registered node generically; `test_compile.py` pins codegen output;
`test_control.py`, `test_observer.py`, `test_storage.py` pin runtime invariants;
`test_integration.py` runs end to end. `cd ui && npm run build` type-checks the UI.

## Your notes


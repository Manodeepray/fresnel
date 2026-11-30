# Runtime: launch, control, observers, storage (`fresnel/runtime/`)

## What it is

Everything that happens around a running script: starting it as a detached
process, pausing/resuming/stopping it safely, dispatching observers each step,
and storing metrics. Torch-free, so the API can import all of it.

## Why

- **Zero infrastructure**: a polled JSON file instead of Redis, a DuckDB file
  instead of Postgres. `pip install` and run.
- **Safe control**: commands apply only at step boundaries, and pause
  checkpoints first, so you can always resume or inspect a paused run.
- **Observers never crash training**: analysis bugs are caught and logged.

## How it works

### Run directory (`fresnel/runtime/control.py:93` `RunDirs`)

```
.fresnel/runs/<run_id>/
  graph.json  run.py  control.json  status.json  stdout.log
  checkpoints/  step200.pt … paused.pt  final.pt
  artifacts/    dataset.json  samples_<step>.json  logit_lens_<step>.npy
```

`FRESNEL_HOME` (default `.fresnel/`, env var or `--home`) holds `runs/` and `graphs/`.

### Launch (`fresnel/runtime/launch.py`)

`prepare` (`:50`) validates, compiles, and writes the run dir. `launch` (`:75`)
runs `Popen([python, run.py], cwd=Path.cwd(), start_new_session=True)`
(`:97`), so the run outlives the API and the terminal. `is_alive` (`:109`) and
`reap_finished` (`:144`) keep status honest when a process dies.

### Control file (`fresnel/runtime/control.py`)

- `ControlCommand` (`:39`): `pause_safe`, `pause_force`, `resume`, `stop`, `checkpoint`.
- `RunStatus` (`:56`): `starting`, `running`, `paused`, `stopping`, `stopped`, `finished`, `failed`.
- `ControlFile.send` (`:166`) writes `control.json` atomically. `poll` (`:179`)
  reads and clears it. `wait_while_paused` (`:202`) blocks until resume/stop.
  `write_status` (`:223`) writes `status.json` (step, loss, checkpoint, pid).
- `NullControl` (`:262`): the same interface doing nothing, for library use with no run dir.
- `list_runs` (`:290`) reads every `status.json`.
- `resolve_run_ref` / `latest_run` (end of file): `run:<id>[/<tag>]`,
  `run:latest`, `run:latest-sft` → checkpoint path. `before=` limits the search
  to checkpoints older than a time (used for lineage).

The loop side is `TrainLoop._handle_control` (`fresnel/lib/train.py:241`).

### Events and observers (`events.py`, `observer.py`)

- `StepEvent` (`events.py:71`): run_id, step, wall_time, loss, scalar metrics.
- `Capture` (`:21`): what an observer needs this step (activations, logits,
  grads), so hooks are installed only on steps where someone fires.
- `BaseObserver` (`:164`): `every`, `on_run_start`, `on_step`, `on_run_end`.
- `ObserverHost` (`observer.py:41`): `dispatch` (`:91`) calls the observers
  that fire, **catches their exceptions**, disables an observer after repeated
  failures (`max_failures=3`, `:49`), and merges returned metrics into the event.

### Storage (`fresnel/runtime/storage.py`)

DuckDB tables `runs`, `metric_points`, `artifacts`, `alerts`. Heavy arrays go
to `.npy` files, with only an index row in DuckDB.

**Connections are short-lived** (`_op` decorator, `:81`). DuckDB lets one
*process* hold a file at a time. If the training process held its connection
for the whole run, the API could not read live metrics. So each operation
opens, works, and closes; `connect` (`:134`) retries for up to `lock_timeout`
seconds if another process holds the lock. Writes are buffered (`buffer=200`
rows), so the trainer holds the lock for milliseconds per flush.
`with storage:` holds one connection across several reads (the API's
WebSocket does this per tick). Regression tests: `tests/test_storage.py`.

**Where the file lives:** a relative `db` path (the default `runs.duckdb`)
resolves against the FRESNEL home, not the working directory
(`metrics_db` in `control.py`), so the default is `.fresnel/runs.duckdb`.
`FRESNEL_HOME` is made absolute at import, and `launch` always passes it to
the run. The trainer, the API and the CLI therefore open the same file
whichever directory each started in. That matters on a remote box, where you
start things from different places.

### Comparison (`fresnel/runtime/compare.py`)

Backs the Runs tab. `summarize_runs` (`:114`) joins `list_runs` with each run's
`graph.json` (trainer, model, graph name) and latest metrics. `parent_of`
(`:49`) finds lineage from `models.from_checkpoint` params. `diff_params`
(`:148`) lists node params that differ between runs (matched by node id).

## How to rebuild it

1. `RunDirs` + `status.json` writes, then `list_runs`.
2. `ControlFile` send/poll with atomic rename; a test that pause → resume works
   across two processes.
3. `Popen` with `start_new_session`.
4. The observer host with exception isolation, then DuckDB storage.

## How to extend it

- **New control command**: add to `ControlCommand`, handle it in
  `_handle_control`, add a button in `ui/src/components/RunControls.tsx`.
- **Redis / Postgres**: implement the same `ControlFile` / `Storage` surface;
  keep the file/DuckDB versions as the default.

## Also in `fresnel/runtime/` (added 2026-11-30)

- `health.py`: run-health alert rules over metric series. They are served with
  `/runs/{id}/metrics` (see [training-tab.md](training-tab.md)).
- `meta.py`: user tags, notes and archive in `<run>/meta.json`, plus
  `delete_run`, which refuses live runs (see [runs-tab.md](runs-tab.md)).
- Both are torch-free, like the rest of `runtime/`.

## Your notes


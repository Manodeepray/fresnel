# 17 · Training Session Manager

> **Status:** Draft v0.1 · Iterable
> **Dependencies:** [05-storage-logging.md](./05-storage-logging.md), [06-intervention-system.md](./06-intervention-system.md)
> **Consumed by:** [14-inference-interp.md](./14-inference-interp.md), [15-evaluation-benchmarking.md](./15-evaluation-benchmarking.md), [08-unified-interface.md](./08-unified-interface.md)

---

## Purpose

Manage the full lifecycle of training runs as persistent, controllable sessions. Training should be headless — launchable from CLI, surviving UI disconnects, and resumable at any time — while remaining fully observable and interruptible from the dashboard. This module enforces the core framework invariant: **every real intervention saves a checkpoint before executing**.

---

## Sub-Components

### 17.1 Process Persistence Daemon

Training processes are launched by a long-running FastAPI daemon that survives UI disconnects, SSH drops, and browser tab closure. tmux is supported but optional — the daemon works without it.

**Why a Python-native daemon instead of tmux-first:**
- Works in Docker and Kubernetes without tmux installed
- No PTY multiplexer needed — log streaming via SSE/WebSocket is sufficient for training jobs
- Session registry in SQLite is portable and crash-recoverable without external dependencies
- tmux can still be layered on top for users who want raw terminal panes

**Daemon stack:**
```
FastAPI daemon (systemd service or nohup)
  ├── POST /sessions/create       → spawn subprocess, assign run_id
  ├── GET  /sessions              → list all sessions + states
  ├── GET  /sessions/{id}/logs    → stream stdout via SSE (Server-Sent Events)
  ├── POST /sessions/{id}/pause   → safe or force pause
  ├── POST /sessions/{id}/resume  → resume from PAUSED
  ├── POST /sessions/{id}/end     → graceful shutdown
  └── POST /sessions/{id}/kill    → SIGKILL (emergency only)

SQLite  (sessions.db)   — session registry, survives daemon restarts
Redis pub/sub           — broadcasts log lines to all attached UI clients in real time
```

**Process launch (process persistence):**
```python
import subprocess, os, sqlite3

def launch_session(run_id: str, train_cmd: list[str], env: dict) -> int:
    log_path = f"logs/{run_id}.log"
    log_file = open(log_path, "w")

    proc = subprocess.Popen(
        train_cmd,
        env={**os.environ, **env},
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,   # detach from parent process group — survives disconnect
    )

    _registry_write(run_id, pid=proc.pid, log=log_path, state="RUNNING")
    return proc.pid

def _registry_write(run_id, pid, log, state):
    with sqlite3.connect("sessions.db") as db:
        db.execute(
            "INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?)",
            (run_id, pid, log, state, time.time()),
        )
```

**Log streaming (attach/detach without PTY):**
```python
# FastAPI SSE endpoint — UI subscribes; survives reconnect
@app.get("/sessions/{run_id}/logs")
async def stream_logs(run_id: str):
    log_path = _registry_read(run_id)["log"]

    async def event_gen():
        with open(log_path) as f:
            f.seek(0, 2)                    # seek to end for live tail
            while True:
                line = f.readline()
                if line:
                    # publish to Redis for multi-client fan-out
                    await redis.publish(f"proceduralinterp:logs:{run_id}", line)
                    yield f"data: {line}\n\n"
                else:
                    await asyncio.sleep(0.1)

    return EventSourceResponse(event_gen())
```

**Session recovery on reconnect:**
```
UI opens → GET /sessions/{run_id}
         → SQLite lookup: state + PID
         → os.kill(pid, 0) to verify process is alive
         → re-subscribe to Redis pub/sub for live log fan-out
         → replay last N lines from log file for dashboard init
```

**tmux as optional overlay:**

For users who want terminal panes alongside the dashboard, the daemon can optionally wrap the subprocess in a tmux session. This is disabled by default and not required for any framework feature.

```python
# config: session.terminal_backend = "none" | "tmux"
if config.terminal_backend == "tmux":
    import libtmux
    server = libtmux.Server()
    session = server.new_session(
        session_name=f"proceduralinterp-{run_id}",
        window_command=" ".join(train_cmd),
    )
    session.active_window.split_window(
        shell=f"proceduralinterp monitor --run-id {run_id}"
    )
```

---

### 17.2 Training Controls

Six controls exposed in the UI and API, each with defined safety semantics.

**Control table:**

| Control | Symbol | API call | Safety behavior |
|---------|--------|----------|----------------|
| PLAY | ▶ | `session.resume()` | Start or resume from paused state |
| PAUSE (safe) | ⏸ | `session.pause(mode="safe")` | Wait up to N steps for checkpoint boundary, then pause |
| PAUSE (force) | ⏹ | `session.pause(mode="force")` | Save emergency checkpoint immediately, suspend now |
| END | ■ | `session.end()` | Graceful shutdown: finish current step, save final checkpoint |
| RESTART | ↩ | `session.restart(from_step=N)` | Restore weights + optimizer state to any prior checkpoint |
| KILL | ⊘ | `session.kill(force=True)` | Emergency stop (SIGKILL); no checkpoint guarantee |

**Safe pause protocol:**
```
User clicks PAUSE (safe)
        │
        ▼
Set signal: pause_requested = True
        │
        ▼
Training loop polls signal at end of each step
        │
        ├── [Within N steps] Checkpoint reached:
        │       ├── Save checkpoint (weights + optimizer + scheduler + RNG states)
        │       ├── Flush metric buffers to DuckDB + PostgreSQL
        │       ├── Set state: PAUSED
        │       └── Notify UI via Redis pub/sub
        │
        └── [After N steps] Deadline reached:
                └── Fall through to PAUSE (force) behavior
```

**Force pause protocol:**
```
User clicks PAUSE (force)
        │
        ▼
Send SIGUSR1 to training process
        │
        ▼
Signal handler in training loop:
        ├── Flush gradient accumulators
        ├── Save emergency checkpoint (tag: "force_pause")
        └── Suspend via signal.pause()
```

**API sketch:**
```python
session = SessionManager.get(run_id="run_042")

session.pause(mode="safe", deadline_steps=5)
session.pause(mode="force")
session.resume()
session.end()
session.restart(from_step=10000)
session.kill()

# Check state
session.state       # → "RUNNING" | "PAUSING" | "PAUSED" | "EVALUATING" | ...
session.step        # → current training step
session.eta()       # → estimated time to completion
```

---

### 17.3 Session State Machine

```
                         ┌─────────────────────────────┐
                         │                             │
                         ▼                             │
     ┌──────┐   launch  ┌─────────┐  pause(safe/force) │
     │ IDLE │ ────────► │ RUNNING │ ──────────────────► │
     └──────┘           └────┬────┘                    │
                             │                   ┌─────────┐
                             │ anomaly/           │ PAUSING │
                             │ end()              └────┬────┘
                             │                        │ checkpoint saved
                             ▼                        ▼
                         ┌──────┐             ┌────────────┐
                         │ ENDED│             │   PAUSED   │
                         └──────┘             └──┬──────┬──┘
                             ▲                   │      │
                             │ end()             │      │ resume()
                      ┌──────────────┐           │      │
                      │ EVALUATING / │ ◄─────────┘      │
                      │ INTERVENING  │                   ▼
                      └──────────────┘           ┌──────────────┐
                                                 │   RESUMING   │
                                                 └──────┬───────┘
                                                        │
                                                        ▼
                                                   [RUNNING]

           KILL (from any state) → FAILED
```

**State persistence:** current state is written to PostgreSQL on every transition and published to Redis pub/sub channel `proceduralinterp:session:{run_id}:state`.

---

### 17.4 Post-Pause Workflow

When a session enters the PAUSED state, the paused model becomes immediately available to all analysis and evaluation modules — without any additional loading step.

**What becomes available on PAUSE:**

| Module | Capability enabled while paused |
|--------|--------------------------------|
| §14 Inference Interp | Full suite: logit lens, activation patch, attention, steering |
| §15 Evaluation | Run any benchmark on the paused checkpoint |
| §03 Feature Discovery | Run SAE training on paused checkpoint activations |
| §06 Interventions | Apply hyperparameter changes, curriculum edits (not weight edits) |
| §16 Prompt Engineering | A/B test prompts on the paused model |
| §18 Novel Analysis | Gradient direction, weight SVD, induction head analysis |

**Paused model access:**
```python
# Framework auto-provides paused model reference to all modules
paused_model = session.get_paused_model()
# → InferenceInterpModel wrapping checkpoint at pause step
# → All modules accept this as model= argument
```

**Resume safety check:**
- Before resuming, check that no weight-modifying intervention is still in-flight
- Confirm all async eval tasks have checkpointed their results
- Restore optimizer state, scheduler state, RNG state from pause checkpoint

---

### 17.5 Multi-Session Orchestration

Run N experiments in parallel; view all from a single dashboard.

**Experiment grid:**
```
┌─────────────────────────────────────────────────────────────────┐
│  Experiment Dashboard                              [+ New Run]  │
├───────────────┬──────────┬──────────┬──────────┬───────────────┤
│ Run ID        │ Status   │ Step     │ GPU       │ Loss / MMLU  │
├───────────────┼──────────┼──────────┼──────────┼───────────────┤
│ run_040       │ RUNNING  │  42,100  │ GPU 0-3   │ 2.14 / 0.58  │
│ run_041       │ PAUSED   │  18,500  │ GPU 4-7   │ 2.31 / 0.52  │
│ run_042       │ RUNNING  │   5,200  │ GPU 8-11  │ 2.89 / —     │
│ run_043       │ ENDED    │ 100,000  │ —         │ 1.82 / 0.71  │
└───────────────┴──────────┴──────────┴──────────┴───────────────┘
```

**Launching parallel runs:**
```python
orchestrator = SessionOrchestrator()

runs = orchestrator.launch_grid(
    base_config="configs/base_train.yaml",
    sweep={
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "batch_size": [16, 32],
    },
    gpus=[[0,1,2,3], [4,5,6,7], [8,9,10,11]],
    max_parallel=3,
)

orchestrator.wait_all()
orchestrator.compare(runs, metric="mmlu_accuracy")   # → LeaderboardView
```

**Resource allocation:**
- Each session declares GPU/CPU/RAM requirements in config
- Orchestrator queues runs if resources unavailable; resumes as GPUs free up
- Inter-session isolation: separate process groups, no shared VRAM

---

### 17.6 Session Persistence

Session state survives UI restarts, network drops, and process crashes.

**Persistence layer:**

| Data | Backend | TTL |
|------|---------|-----|
| Session metadata (run_id, state, step, config) | PostgreSQL | Forever |
| Live metric stream | Redis pub/sub | Ephemeral (subscribe on reconnect) |
| Metric history | DuckDB | Forever |
| Checkpoint files | Local disk / S3 | Per retention policy (§05) |
| Alert history | PostgreSQL | Forever |
| tmux session output | tmux scrollback buffer | Until session ends |

**Reconnect protocol:**
```python
# UI reconnects (e.g., after browser refresh)
session = SessionManager.find(run_id="run_042")
if session.is_alive():
    # Re-subscribe to Redis pub/sub for live metrics
    session.reattach_stream(websocket=ws)
    # Replay last N metric points for dashboard initialization
    session.replay_metrics(last_n_steps=200)
else:
    # Session crashed — report last known state + final checkpoint
    session.recover_from_postgres()
```

---

### 17.7 Distributed Support

Support for multi-GPU (DDP / FSDP) and multi-node (torchrun) training, including Kubernetes pod management.

**Distributed modes:**

| Mode | Launch method | Session coordination |
|------|--------------|---------------------|
| Single GPU | `python train.py` | Single tmux pane |
| Multi-GPU DDP | `torchrun --nproc-per-node=N` | Rank 0 reports; tmux on rank 0 |
| Multi-GPU FSDP | `torchrun --nproc-per-node=N` | Rank 0 reports; others silent |
| Multi-node | `torchrun --nnodes=M` | Rank 0 aggregates; Redis coordination |
| Kubernetes | Pod per node | K8s Jobs API; rank 0 pod = control plane |

**Pause synchronization across ranks:**
```
Rank 0 receives pause signal
        │
        ├── Broadcast pause token via torch.distributed.broadcast()
        ├── All ranks finish current microstep
        ├── All ranks call barrier()
        ├── Rank 0 saves full checkpoint (sharded or full depending on FSDP mode)
        └── All ranks suspend
```

**Kubernetes config:**
```yaml
session_manager:
  distributed:
    backend: kubernetes
    namespace: proceduralinterp
    image: proceduralinterp/trainer:latest
    resources:
      gpu_per_pod: 8
      memory: "256Gi"
    restart_policy: Never          # do not auto-restart on crash
    checkpoint_pvc: training-checkpoints
    redis_service: redis-cluster
```

---

## Session Config (Full YAML)

```yaml
session:
  run_id: run_042
  experiment_name: "GPT-2 medium ablation study"
  script: "train.py"
  config: "configs/gpt2_medium.yaml"

  resources:
    gpus: [0, 1, 2, 3]
    distributed: ddp

  checkpoint:
    every_n_steps: 1000
    keep_last_n: 10              # prune older checkpoints
    keep_milestones: [1, 100, 1000, 5000, 10000, 50000]

  pause:
    safe_deadline_steps: 5       # max steps to wait for checkpoint boundary
    auto_resume_after_eval: true # automatically resume after scheduled evals

  persistence:
    backend: postgresql
    metrics_backend: duckdb
    redis_url: "redis://localhost:6379"

  notifications:
    on_state_change: [slack, email]
    on_anomaly: [slack]
    on_complete: [slack, email]
```

---

## Data Flow

```
User (UI / CLI / API)
        │
        ├── launch(run_id, config)
        │       ├── FastAPI daemon: Popen(start_new_session=True)
        │       ├── PID + log path written to SQLite registry
        │       ├── (optional) tmux session created if terminal_backend=tmux
        │       └── state: IDLE → RUNNING
        │
        ├── pause(mode="safe")
        │       ├── signal written to Redis + SIGUSR1
        │       ├── training loop polls → saves checkpoint
        │       └── state: RUNNING → PAUSING → PAUSED
        │
        ├── [PAUSED: all analysis modules attach to paused model]
        │
        ├── resume()
        │       ├── safety check (no in-flight interventions)
        │       ├── restore optimizer / scheduler / RNG state
        │       └── state: PAUSED → RESUMING → RUNNING
        │
        └── end() / kill()
                └── state: RUNNING → ENDED / FAILED
```

---

## Open Questions

- [x] tmux dependency in containers: **resolved** — daemon uses `subprocess.Popen(start_new_session=True)` + SQLite as the default. tmux is opt-in via `session.terminal_backend = "tmux"` for users who want terminal panes. Docker/K8s environments use the daemon path with no tmux dependency.
- [ ] Safe pause deadline: 5 steps is too short if steps take minutes (large models); should the deadline be time-based rather than step-based?
- [ ] Multi-node pause: what happens if rank 0 receives pause signal but network partition prevents broadcast to other nodes?
- [ ] FSDP checkpointing: full state dict vs. sharded state dict — which to use for pause checkpoints? Sharded is faster to save but requires all GPUs to reconstruct.
- [ ] Session recovery after crash: how to distinguish "training completed normally" from "process crashed at step N"?
- [ ] Should KILL mode attempt a best-effort checkpoint (save what's in memory) or is a hard stop safer?
- [ ] UI reconnect: how long to replay metric history on reconnect? Too long slows down reattachment; too short loses context.

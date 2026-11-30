# Training tab (`ui/src/tabs/TrainingTab.tsx`)

## What it is

One run, watched closely. A run list on the left; on the right a header with
status, step, loss, and **pause / resume / ckpt / stop**, then four panes:

- **metrics**: every logged series, grouped by key prefix: `loss`,
  evaluation (`val_*`), rewards (`reward*`), policy health (`kl`, `entropy`,
  `completion_len`, `grad_norm`, `logps/*`), and other.
- **rewards**: one curve per reward function (GRPO) or the preference rewards
  (DPO). Reward hacking shows up as components diverging.
- **generations**: the samples the trainer logs every `sample_every` steps:
  one prompt's whole GRPO group with per-reward scores, or DPO chosen/rejected
  pairs. A step selector browses older samples.
- **dataset**: train/val sizes, the template, sample rows, and a length histogram.

## Why

Canvas says *what* to train; this says *how it's going*. TRL-style trainers
are only debuggable if you can see generations and per-reward curves next to
the loss.

## How it works

- Polls every 2 s while the run is live (`POLL_MS`), then stops: `GET
  /runs/{id}/metrics`, `/samples[?step=]`, `/runs/{id}`, plus `/dataset` once.
- `groupOf(key)` (`TrainingTab.tsx:29`) assigns charts to groups. New metric
  keys appear automatically.
- After a control command, `poke` restarts polling (a paused run is still
  live, so polling continues anyway).
- The trainer writes `artifacts/dataset.json` at start (`task.preview()`) and
  `samples_<step>.json` from `ObjectiveOutput.samples`. `api/training.py`
  serves them from disk, so the tab works even with no DuckDB logger
  (except the metrics pane, which needs a **DuckDB Log** node).

## How to rebuild it

1. A run list from `GET /runs`.
2. A metrics fetch → one `MetricChart` per key.
3. Grouping by prefix; then the samples table (flatten nested reward dicts into columns).
4. The dataset pane from `dataset.json`.

## How to extend it

- A new trainer's metrics need nothing. To give them their own group, add a
  prefix rule in `groupOf` and a title in `GROUP_TITLE`.
- New sample shapes render as table columns automatically. Nested dicts
  become `parent.child` columns.

## Added 2026-11-30 (evening): alerts and checkpoints

- **Health alerts.** `fresnel/runtime/health.py` holds six conservative rules
  over the logged series: `nonfinite` (red), `kl_spike` and `reward_hacking`
  (orange), and `no_signal`, `overfitting`, `grad_spike` (yellow). `check()`
  returns them worst first and skips a rule that errors, so a health bug never
  breaks the page. `GET /runs/{id}/metrics` returns them as `alerts`
  (`api/main.py:333`), and the tab shows them above the charts (`Alerts` in
  `TrainingTab.tsx`). Because the rules are plain Python on
  `{key: [(step, value)]}`, they work headless and are unit-tested
  (`tests/test_health.py`).
  *Extend:* write `def my_rule(m) -> Alert | None` and append it to `RULES`.
  Keep rules quiet on short series: an alert that cries wolf gets ignored.
- **Checkpoints row.** The run's checkpoints (from `/inspector/checkpoints`,
  filtered by run) appear as buttons. A click calls
  `useNavStore.go('inspector', {checkpoint})`, and the Inspector preselects it.
- **Arriving from another tab.** The Runs tab's "open in Training" sets
  `intent.runId`, which this tab reads once on mount (`take('runId')`).
- **`gpu_mem_gb`** appears under "other" for CUDA runs ([device.md](device.md)).
- **Stage counters (multi-stage runs, added 2026-11-30).** The header reads
  `overall step 650/900 · grpo 50/150`. When the status has `stages[]`,
  `StageStrip` (`ui/src/tabs/TrainingTab.tsx:386`) draws one card per stage,
  each with its own `done/total` counter, a progress bar, its status
  (pending, running, done, stopped or skipped) and its global step range. The
  running stage has a heavy border. Progress is derived from the global step, so
  every card is right without per-stage polling. Charts need nothing new because the step axis is global. Each
  stage's checkpoints appear in the checkpoints row as `sft_final`,
  `grpo_step000650`, and so on. Types: `StageInfo` in `ui/src/api/types.ts`.

## Your notes


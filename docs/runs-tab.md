# Runs tab (`ui/src/tabs/RunsTab.tsx`, `fresnel/runtime/compare.py`, `api/runs.py`)

## What it is (what is "supposed to be" in it)

Every run you've ever launched, as one table, and the tools to **compare** them.
The Training tab looks at one run deeply; the Runs tab looks at many runs side by side.

- **Table**: run id (with its chart colour), status, trainer, graph,
  step/total, final loss, val accuracy, reward, **from** (the parent run whose
  checkpoint it started from), and last updated. Live runs get inline
  pause/resume/stop.
- **Overlay chart**: tick runs to plot one metric for all of them, with
  x = step or % of run (to compare runs of different lengths).
- **Lineage**: the chain a run descends from, e.g. `grpo1 ← sft1`.
  Clicking a run's "from" also ticks the parent.
- **Config diff**: only the params that differ between the ticked runs
  (e.g. `train.lr: 0.003 | 0.001`). A curve comparison means little until you know which setting changed.

It covers ROADMAP Phase 2 (the experiment orchestrator: many runs, state,
comparison) and the start of Phase 5 (tracking: lineage, which run came from which).

## Why it is built this way

**A run's directory is the record.** `graph.json` + `status.json` + DuckDB
metrics already say everything about a run. There is no experiments table to
keep in sync and nothing to migrate, so deleting a run directory removes it
from the tab.

## How it works

- `summarize_runs` (`compare.py:114`): `list_runs` plus, for each run, the
  trainer/model/graph name from `graph.json` and the latest `SUMMARY_KEYS`
  (`:31`) metrics from DuckDB. A missing or locked DB yields rows without
  metrics rather than an error.
- `parent_of` (`:49`): looks at `models.from_checkpoint` params
  (`CHECKPOINT_SOURCES`, `:28`). `run:<id>` names the parent. `run:latest-sft`
  is resolved the way the run resolved it at launch: the newest SFT run whose
  final checkpoint is **older than this run's start** (`latest_run(...,
  before=)`). Later SFT runs therefore never steal the parent.
- `diff_params` (`:148`): flattens each graph to `{"<node id>.<param>": value}`
  and keeps keys whose values differ. Nodes are matched by id, which stays
  stable when you edit and re-run a graph.
- API: `GET /api/compare/runs`, `GET /api/compare/diff?ids=a,b` (`api/runs.py`).
- UI: polls every 3 s while any run is live. The overlay chart is one SVG
  built from each ticked run's `GET /runs/{id}/metrics`.

Tests: `tests/test_compare.py`.

## How to rebuild it

1. A table from `GET /runs`.
2. Enrich rows from `graph.json` (trainer, graph name).
3. Ticks + overlay of `/metrics` for each ticked run.
4. `parent_of` for lineage, then `diff_params`.

## How to extend it

- **New column**: add the metric key to `SUMMARY_KEYS` and a column in `RunsTab.tsx`.
- **New lineage source** (e.g. a future `wsp.apply_edit` node that loads a
  checkpoint): add `{"node.type": "param"}` to `CHECKPOINT_SOURCES`.
- Later (Phase 5): tags, notes, git commit per run. They'd be stored in the run dir, e.g. `meta.json`.

## Added 2026-11-30 (evening): tracking-lite

- **Tags, notes, archive.** These live in `<run>/meta.json`, written by
  `fresnel/runtime/meta.py` (`read_meta :37`, `update_meta :45`). They sit
  beside the run rather than in DuckDB, so they travel with the run directory.
  The trainer never touches them. `summarize_run` merges them into each row.
  API: `PATCH /compare/runs/{id}/meta` (`api/runs.py:44`), which changes only
  the fields sent.
- **Delete.** `delete_run` (`meta.py:67`) removes the run directory and its
  DuckDB rows (`Storage.delete_run`). It **refuses a live run** with a 409,
  unless the recorded pid is dead (crash or reboot). The UI asks for
  confirmation and suggests archive as the soft option.
- **Filter.** A text filter over id, graph, trainer, tags and notes, plus a
  status filter. Archived runs are hidden unless "show archived" is ticked. A
  ticked (overlaid) run stays visible even if archived.
- **Export CSV.** Client-side (`exportCsv` in `RunsTab.tsx`): one line per
  visible run, with summary metrics as columns. No endpoint is needed.
- **Row panel.** Click a run id to edit its tags and notes, archive or
  unarchive it, delete it, or open it in Training (`useNavStore`).
- Not yet: git commit per run (Phase 5), or per-step metric export (use DuckDB
  directly: `.fresnel/runs.duckdb`, table `metric_points`).

## Your notes


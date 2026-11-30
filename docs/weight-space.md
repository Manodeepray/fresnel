# Weight-space programming (`fresnel/wsp.py`, `fresnel/runtime/wsp.py`, Weight-space tab)

## What it is

Change what a model does by **editing its weights with a program**: no
gradient descent, no training loop. An **edit program** is Python with one
entry point:

```python
def edit(ctx):
    ...  # change ctx.model's weights in place, however you like
```

The agent (profile `weight-space`) or a person writes it. FRESNEL runs it,
meters it, measures what changed, and scores the result on data the program
never saw. Every attempt is kept until you discard it.

## Why it is built this way

**The method is not fixed.** An earlier draft hard-coded one recipe (contrast
direction → top-k columns → rank-1 project-out). That makes WSP a tool, not
programming: the point (ROADMAP Phase 9) is that the agent reasons about the
model and writes whatever edit fits. So FRESNEL owns only what has to be
trustworthy whoever wrote the program:

| Guarantee | Where |
|---|---|
| Runs out of process, on a copy; the base checkpoint is only read | `runtime/wsp.py:230` `run_program`, `runtime/wsp_worker.py:117` `main` |
| Forward-pass budget, charged per sequence, stopped *before* the pass that overruns | `runtime/wsp_worker.py:98` `_meter`, `lib/wsp.py:51` `Budget` |
| The program sees training-split examples only; held-out scoring happens in the parent after it exits | `runtime/wsp.py:150` `_examples`, `lib/wsp.py:279` `heldout_eval` |
| ΔW is recovered by diffing the weights, so it is exact whatever the program did | `runtime/wsp.py:162` `_diff` |
| Wall-clock timeout (default 300 s); crashes and overruns come back as results | `run_program` |

The recipe survives as **primitives** in `fresnel.wsp` (`lib/wsp.py`) that a
program may import: `capture` (:83, residual + write-matrix inputs at one
position), `contrast_direction` (:126), `score_columns` (:142, each column's
share of the gap along the direction), `rank1_delta` (:178, `ΔW = −α·u·cᵀ`),
`apply_deltas` (:201, on a copy; `sign=-1` reverts), `contrast_rank1` (:211, the
three chained), `projection_trace` (:270). The starter template
(`runtime/wsp.py:58`) uses `contrast_rank1`; it is a starting point, not the rule.

## How it works

1. **Request.** `POST /wsp/edits {base, code, goal, budget, n_eval, parent}`
   (UI "run edit") or the agent's `run_weight_edit` (risk `act`). Both call
   `run_program`.
2. **Edit dir.** `<home>/runs/wsp-<hex8>/` gets `wsp/program.py`, `wsp/job.json`
   (base path, budget, up to 512 training-split `{prompt, answer}` pairs) and a
   synthetic `graph.json` (a `models.from_checkpoint` node on the base plus the
   base run's data node), so **lineage, the Runs tab, `evaluate_checkpoint` and
   the Inspector work on edits unchanged**.
3. **Worker.** `python -m fresnel.runtime.wsp_worker <dir>` loads the base,
   deep-copies it, meters both, builds `Ctx` (`wsp_worker.py:33`), imports the
   program and calls `edit(ctx)` under `torch.no_grad()`. It writes
   `checkpoints/edited.pt` (base format: config, vocab, new weights) and
   `wsp/result.json` (`ok`, `error`/`traceback`, `passes`, `notes`, `report`).
4. **Score.** The parent diffs base vs edited (`wsp/delta.pt`, per-matrix
   ‖ΔW‖, ‖ΔW‖/‖W‖, fraction changed, rank, rank-1 energy, a layer × 16 column-block
   heatmap, per-layer bars) and runs `heldout_eval` on the base run's validation
   problems: base vs edited accuracy (greedy), answers changed, mean next-token
   KL base→edit, every row for replay. All of it goes in `wsp/edit.json`.
5. **Keep or drop.** `PATCH /wsp/edits/{id} {state: accepted|draft}`; `DELETE`
   removes the dir (`discard`, :422). An accepted edit is a checkpoint
   (`run:wsp-<hex8>/edited`) you can inspect, evaluate, or edit again.

### The `ctx` API

| | |
|---|---|
| `ctx.model` | the copy; whatever its weights are when `edit` returns is the edit |
| `ctx.base` | the unedited model (read only) |
| `ctx.examples` | training-split `{"prompt", "answer"}` pairs |
| `ctx.answers(prompts, model=None)` | greedy first-line answers (metered: one pass per token per prompt) |
| `ctx.adapter` | the Inspector adapter of `ctx.model`: `write_matrices(l)`, `write_modules(l)` (`lib/inspector/model.py`), `run` |
| `ctx.encode` / `ctx.decode` | the char tokenizer |
| `ctx.budget` | `Budget(limit, used)` |
| `ctx.note(text)`, `ctx.report[...]` | shown with the attempt; returning a dict merges into `report` |

### The tab (`ui/src/tabs/WeightSpaceTab.tsx`)

- **Left:** goal, base checkpoint (earlier edits are offered as bases too, to
  stack edits), budget, held-out n, **ask the agent** (opens the Agent tab with a
  new `weight-space` session and a drafted request via `useNavStore` intent
  `agent`), the template button, and the attempt list (author, kept, held-out
  base→edit and Δ).
- **Center:** the program editor (with "revising <id>" when iterating, so
  attempts chain through `parent`), then for the selected attempt: notes and
  report, the ΔW heatmap, bars and matrix table, and **compare on a prompt**
  (`POST /wsp/edits/{id}/compare`: per layer × token ‖resid_edit − resid_base‖,
  and both models' next token at every position).
- **Right:** scoreboard (what it was tuned on vs scored on, and the noise
  floor ≈ 1/n), keep / revise / inspector / discard, and the replay of changed
  held-out answers.

### Agent

Profile `weight-space` (`fresnel/agent/profiles.py`): read-only tools, the
`inspect_*` tools, `weight_edit_template`, `run_weight_edit`,
`list_weight_edits`, `read_weight_edit`, `compare_weight_edit` and `write_node`
(to add a primitive as a plugin). Skill `weight-edit`
(`fresnel/agent/skills/weight-edit.md`) is the loop: inspect → hypothesis →
program → run → judge on held-out → revise with `parent`. The agent never
deletes attempts.

## Rebuild it from scratch

1. `lib/wsp.py`: `Budget`, then the primitives. Test that `rank1_delta` with
   α=1 zeroes `u·W[:, cols]` and leaves other columns identical.
2. `runtime/wsp_worker.py`: load, copy, meter with a forward pre-hook on the
   root module, call `edit`, save, write `result.json`.
3. `runtime/wsp.py`: make the edit dir, pick training examples, run the
   worker with a timeout, diff, `heldout_eval`, write `edit.json`.
4. `api/wsp.py`: a thin router. 5. The agent tools in `agent/lab_tools.py`.
6. The tab. Tests: `tests/test_wsp.py`.

## Extend it

- A new primitive: a function in `lib/wsp.py`, exported from `fresnel/wsp.py`,
  with a test. Or, without touching FRESNEL, a plugin module the program imports.
- Other models: anything `fresnel.inspector.adapt` handles works; the HF GPT-2
  adapter (TODO) needs `write_modules` too.
- Held-out scoring for non-arithmetic datasets: extend `heldout_eval` (it returns
  `available: False` today for plain text).
- Later: an edit program as a canvas node graph (`wsp.*` nodes) compiling to the
  same `def edit(ctx)` file.

## Limits

- The program is trusted Python on this machine (same model as plugins); the
  separate process protects the base and the server, not the machine. Keep
  `fresnel serve --token` on shared networks.
- The program could import the dataset itself and read the held-out split; the
  harness does not hand it over, but it does not sandbox imports.
- `POST /wsp/edits` blocks until the program ends (fine for CPU-sized models).

## Your notes

---
name: weight-edit
description: Change a model's behaviour by writing and iterating weight-edit programs (no training).
---
An edit program is Python with `def edit(ctx)`. You decide the method.

1. **Understand the goal and the base.** `list_checkpoints`, `evaluate_checkpoint(base)`
   for the starting score. Use `inspect_*` (direction, patching, lens, weights) to form
   a hypothesis about *where* the behaviour lives before editing anything.
2. **Start from `weight_edit_template`.** Its docstring is the ctx API:
   `ctx.model` (the copy you change in place), `ctx.base` (read only),
   `ctx.examples` (training-split prompt/answer pairs), `ctx.answers(prompts, model=)`,
   `ctx.adapter` (`write_matrices(layer)`, `write_modules(layer)`, `run`),
   `ctx.note(text)`, `ctx.report[...]`. `fresnel.wsp` has primitives:
   `capture`, `contrast_direction`, `score_columns`, `rank1_delta`, `apply_deltas`,
   `contrast_rank1`. Any torch code works: scale a head, project a direction out of
   a matrix, truncate an SVD, add to a bias.
3. **Run it** with `run_weight_edit(base, code, goal=...)`. Every forward pass
   (per sequence) costs budget; generation costs one pass per token per prompt.
   Keep probe sets small (32-128 prompts). Errors and budget overruns come back as
   results: read `result.error` / `traceback`, fix, run again.
4. **Judge on the held-out score only.** `heldout.base_accuracy -> edited_accuracy`
   is measured on problems your program never saw. `kl_base_to_edit` is how much
   else moved: a big KL for a small gain means a blunt edit. Check `weights`
   (`frac_changed`, `rank`, `relative`) — smaller, lower-rank edits are better.
5. **Iterate** with `parent=<previous id>` so the attempts form a chain. Change one
   thing per attempt (layer, k, alpha, method) and say what you expect before running.
6. `compare_weight_edit(id, prompt)` shows which layers' streams moved on a prompt.
7. **Report**: a table of attempts (id, change, held-out base→edit, KL, ΔW size), what
   you learned, and the one you recommend. The user accepts or discards in the
   Weight-space tab; you never delete attempts.
Do not tune on held-out prompts, and do not claim a gain smaller than ~1/n of the
held-out set (noise).

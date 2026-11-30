---
name: feedback-coding-restrictions
description: Execution limits for FRESNEL sessions — no training/GPU work; tests and CPU smoke runs are fine; ask before networked/long/destructive actions; ~70% context cap
metadata:
  node_type: memory
  type: feedback
  originSessionId: 89fe7701-48db-43c9-a681-c90433ad6693
  modified: 2026-11-30T15:11:52.083Z
---

**Never run training.** No long training jobs, no GPU work. CPU smoke runs of a
few steps (e.g. 12 steps of `examples/graphs/arith_sft.json`) are fine to verify
changes. Running pytest, ruff, mypy and `npm run build` is expected.

(Superseded 2026-11-30: the older rule "never execute Python at all" from the
2026-05 sessions. It ended when Claude took over implementation, see
[[feedback-claude-role]].)

**Ask before networked, long-running or destructive actions:** pip installs,
model/dataset downloads, deleting runs. Approval for one does not carry over to
the next. The user approved installing transformers and downloading GPT-2 small
on 2026-11-30.

**Stay under about 70% of context in a session.** Check in rather than push past it.

**Why:** the user's machine and budget, and they want to direct work at key points.

**How to apply:** verify with tests and short CPU smokes. Leave real training and
GPU runs to the user unless they say otherwise.

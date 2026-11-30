"""Weight-space programming toolbox (ROADMAP Phase 9). See `fresnel/lib/wsp.py`.

These are *primitives* for edit programs, not the method. An edit program is a
Python file with `def edit(ctx)` that changes `ctx.model`'s weights however it
likes; `fresnel.runtime.wsp.run_program` runs it under a forward-pass budget and
scores the result on held-out data (docs/weight-space.md). `contrast_rank1` is
one recipe built from these pieces, used by the starter template:

    out = wsp.contrast_rank1(model, positive, negative, [{"layer": 1, "k": 16}])
    out["edited"]   # a modified copy; `model` is untouched
"""

from __future__ import annotations

from fresnel.lib.wsp import (
    MATRICES,
    Budget,
    BudgetExceeded,
    Capture,
    apply_deltas,
    capture,
    contrast_direction,
    contrast_rank1,
    heldout_eval,
    projection_trace,
    rank1_delta,
    save_edited,
    score_columns,
)

__all__ = [
    "MATRICES",
    "Budget",
    "BudgetExceeded",
    "Capture",
    "apply_deltas",
    "capture",
    "contrast_direction",
    "contrast_rank1",
    "heldout_eval",
    "projection_trace",
    "rank1_delta",
    "save_edited",
    "score_columns",
]

"""Public Inspector API: look inside one model (or checkpoint) with no training.

Five views, each a plain function over a model and some text:

1. `logit_lens` / `tuned_lens` (+ `fit_tuned_lens`) -- what each layer predicts
2. `attention`  -- head patterns with automatic head-type labels
3. `activation_patching` -- which activations cause the answer
4. `find_direction` / `locate_direction` / `export_direction` -- concept
   directions and the weight columns that write them (the bridge to editing)
5. `weight_stats` / `weight_diff` -- spectra, norms, and checkpoint-to-checkpoint dW

`load("run:<id>")` gives you a model to point them at.
"""

from __future__ import annotations

from fresnel.lib.inspector.attention import attention, head_scores
from fresnel.lib.inspector.directions import (
    export_direction,
    find_direction,
    locate_direction,
)
from fresnel.lib.inspector.lens import TunedLens, fit_tuned_lens, logit_lens, tuned_lens
from fresnel.lib.inspector.model import (
    Cache,
    NanoGPTAdapter,
    adapt,
    load,
    register_adapter,
)
from fresnel.lib.inspector.patching import activation_patching
from fresnel.lib.inspector.weights import weight_diff, weight_stats

__all__ = [
    "Cache",
    "NanoGPTAdapter",
    "TunedLens",
    "activation_patching",
    "adapt",
    "attention",
    "export_direction",
    "find_direction",
    "fit_tuned_lens",
    "head_scores",
    "load",
    "locate_direction",
    "logit_lens",
    "register_adapter",
    "tuned_lens",
    "weight_diff",
    "weight_stats",
]

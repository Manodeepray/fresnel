"""
LogitLensDecoder — decodes intermediate hidden states via the unembedding matrix.

Tracks how each layer's "belief" about the next token evolves across training.
Optionally upgrades to TunedLens for more faithful decoding on production models.

See system-design/01-training-dynamics.md §1.2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from .base import InterpModule

if TYPE_CHECKING:
    import torch


@dataclass
class LogitLensDecoder(InterpModule):
    """
    Args:
        layers:          "all" or list of layer name substrings
        every_n_steps:   decode only every N steps (expensive)
        top_k:           number of top predicted tokens to store
        use_tuned_lens:  upgrade to TunedLens if probes are available
    """

    layers: str | list[str] = "all"
    every_n_steps: int = 100
    top_k: int = 5
    use_tuned_lens: bool = False

    @property
    def name(self) -> str:
        return "logit_lens"

    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        if step % self.every_n_steps != 0:
            return {}

        # TODO:
        # 1. For each hooked layer, retrieve cached hidden state h
        # 2. logits = h @ W_U.T   (+ b_U if available)
        # 3. top_k_tokens = argsort(softmax(logits))[-top_k:]
        # 4. Store (step, layer, token, logprob) tuples

        return {}

    def get_config(self) -> dict[str, Any]:
        return {
            "layers": self.layers,
            "every_n_steps": self.every_n_steps,
            "top_k": self.top_k,
            "use_tuned_lens": self.use_tuned_lens,
        }

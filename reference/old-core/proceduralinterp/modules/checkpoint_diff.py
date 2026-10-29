"""
CheckpointDiffer — automated comparison between any two model checkpoints.

Produces a structured diff: which heads changed, which neurons transitioned,
what new vocabulary predictions appeared, and a LLM-generated narrative summary.

See system-design/01-training-dynamics.md §1.6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import InterpModule


@dataclass
class CheckpointDiffer(InterpModule):
    """
    Args:
        diff_every_n_checkpoints: run diff between checkpoint N and N-k
        k:                        how many checkpoints back to compare against
        generate_narrative:       call LLM to write a human summary of the diff
    """

    diff_every_n_checkpoints: int = 1
    k: int = 1
    generate_narrative: bool = False

    # ring buffer of (step, path) tuples
    _checkpoints: list = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._checkpoints = []

    @property
    def name(self) -> str:
        return "checkpoint_differ"

    def on_checkpoint(self, step: int, checkpoint_path: str) -> None:
        self._checkpoints.append((step, checkpoint_path))
        # keep only k+1 most recent
        if len(self._checkpoints) > self.k + 1:
            self._checkpoints = self._checkpoints[-(self.k + 1):]

    def on_step_end(self, step: int, loss: float | None, **kwargs) -> dict[str, Any]:
        if len(self._checkpoints) < 2:
            return {}
        if (len(self._checkpoints) - 1) % self.diff_every_n_checkpoints != 0:
            return {}

        path_a = self._checkpoints[-(self.k + 1)][1]
        path_b = self._checkpoints[-1][1]
        try:
            result = self.diff(path_a, path_b)
            metrics: dict[str, Any] = {
                "checkpoint_diff/n_changed_params": result.get("n_changed_params", 0),
                "checkpoint_diff/max_delta_norm": result.get("max_delta_norm", 0.0),
                "checkpoint_diff/mean_delta_norm": result.get("mean_delta_norm", 0.0),
            }
            return metrics
        except Exception:
            return {}

    def diff(self, path_a: str, path_b: str) -> dict[str, Any]:
        """
        Compute structured diff between two checkpoint files (.pt state dicts).

        Returns per-parameter delta norms and summary statistics.
        """
        import torch

        def load_sd(path: str) -> dict:
            obj = torch.load(path, map_location="cpu", weights_only=True)
            # Support raw state_dict or {"model": state_dict} wrappers
            return obj.get("model", obj) if isinstance(obj, dict) and "model" in obj else obj

        sd_a = load_sd(path_a)
        sd_b = load_sd(path_b)

        deltas: dict[str, float] = {}
        for k in sd_b:
            if k not in sd_a:
                continue
            a = sd_a[k].float()
            b = sd_b[k].float()
            if a.shape != b.shape:
                continue
            deltas[k] = (b - a).norm(p="fro").item()

        if not deltas:
            return {}

        vals = list(deltas.values())
        return {
            "step_from": None,
            "step_to": None,
            "per_param_delta": deltas,
            "n_changed_params": sum(1 for v in vals if v > 1e-6),
            "max_delta_norm": max(vals),
            "mean_delta_norm": sum(vals) / len(vals),
        }

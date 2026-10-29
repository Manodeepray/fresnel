"""Public training API. What `train.*` nodes target and generated scripts call."""

from __future__ import annotations

from fresnel.lib.train import TrainLoop, loop

__all__ = ["TrainLoop", "loop"]

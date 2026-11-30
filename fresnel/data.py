"""Public dataset API. What `data.*` nodes target and generated scripts call."""

from __future__ import annotations

from fresnel.lib.data import CharDataset, char_dataset
from fresnel.lib.tasks import ArithmeticTask, arithmetic

__all__ = ["ArithmeticTask", "CharDataset", "arithmetic", "char_dataset"]

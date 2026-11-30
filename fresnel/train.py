"""Public training API. What `train.*` nodes target and generated scripts call."""

from __future__ import annotations

from fresnel.lib.objectives import (
    DPO,
    GRPO,
    LanguageModeling,
    Objective,
    ObjectiveOutput,
)
from fresnel.lib.train import Pipeline, Stage, TrainLoop, dpo, grpo, loop, sft

__all__ = [
    "DPO",
    "GRPO",
    "LanguageModeling",
    "Objective",
    "ObjectiveOutput",
    "Pipeline",
    "Stage",
    "TrainLoop",
    "dpo",
    "grpo",
    "loop",
    "sft",
]

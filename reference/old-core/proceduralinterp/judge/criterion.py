"""
Criterion — a single scoring dimension used by the LLM judge.
Loaded from YAML files in the criteria/ directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from pydantic import BaseModel
import yaml


class Criterion(BaseModel):
    name: str
    description: str
    scale: str = "0-10"              # e.g. "0-10", "0-1", "pass/fail"
    weight: float = 1.0
    prompt_template: str             # {output} and {context} are substituted
    fail_below: float | None = None  # score below this → critical alert


class CriteriaSet(BaseModel):
    criteria: list[Criterion]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CriteriaSet":
        data = yaml.safe_load(Path(path).read_text())
        return cls(**data)

    @classmethod
    def from_preset(cls, preset: str) -> "CriteriaSet":
        """Load a built-in preset: 'safety', 'quality', 'alignment'."""
        here = Path(__file__).parent / "criteria"
        return cls.from_yaml(here / f"{preset}_default.yaml")

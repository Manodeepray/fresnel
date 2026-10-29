"""
Experiment and Run data models.

An Experiment groups one or more Runs (e.g. a hyperparameter sweep).
A Run maps 1-to-1 with a training process and a session in Module 17.
"""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field
import time
import uuid


class RunState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    RESUMING = "resuming"
    EVALUATING = "evaluating"
    INTERVENING = "intervening"
    ENDED = "ended"
    FAILED = "failed"


class RunConfig(BaseModel):
    """Serialisable snapshot of how a run was launched."""
    script: str
    config_path: str | None = None
    gpus: list[int] = Field(default_factory=list)
    distributed: str = "none"       # "none" | "ddp" | "fsdp" | "torchrun"
    extra_args: dict[str, Any] = Field(default_factory=dict)
    checkpoint_every_n_steps: int = 1000
    safe_pause_deadline_steps: int = 5


class Run(BaseModel):
    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}")
    experiment_id: str
    name: str | None = None
    state: RunState = RunState.IDLE
    config: RunConfig
    current_step: int = 0
    total_steps: int | None = None
    loss: float | None = None
    pid: int | None = None
    log_path: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    ended_at: float | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""

    def transition(self, new_state: RunState) -> "Run":
        self.state = new_state
        self.updated_at = time.time()
        return self


class Experiment(BaseModel):
    experiment_id: str = Field(default_factory=lambda: f"exp_{uuid.uuid4().hex[:8]}")
    name: str
    description: str = ""
    runs: list[str] = Field(default_factory=list)  # list of run_ids
    created_at: float = Field(default_factory=time.time)
    tags: list[str] = Field(default_factory=list)
    sweep_config: dict[str, Any] | None = None      # hyperparameter sweep spec

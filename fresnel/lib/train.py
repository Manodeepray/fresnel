"""The training loop.

This is the `ProcessNode`'s implementation and the place three of FRESNEL's
invariants actually live:

* **Control is polled at step boundaries only.** Never mid-backward. That is
  what makes a pause safe and a checkpoint consistent.
* **Every state change checkpoints before acting.** Pause included.
* **Hooks are installed per-step, only for what a firing observer declared.**
  Zero observers means zero instrumentation.

It is also a plain class with a plain constructor, usable from a hand-written
script with no graph, no canvas and no FRESNEL runtime directory. That is not a
nicety -- the library has to stand alone, or the visual layer is all there is.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fresnel.lib.devices import memory_gb, resolve_device
from fresnel.lib.models import Hookable
from fresnel.lib.objectives import (
    DPO,
    GRPO,
    LanguageModeling,
    Objective,
    ObjectiveOutput,
    task_accuracy,
)
from fresnel.lib.rewards import Reward
from fresnel.runtime.control import (
    ControlCommand,
    ControlFile,
    NullControl,
    RunStatus,
)
from fresnel.runtime.events import Capture, Observer, RunContext, StepEvent
from fresnel.runtime.observer import ObserverHost
from fresnel.runtime.storage import Storage


class Pipeline:
    """Several training stages run back to back as one run.

    `sft -> grpo -> dpo` in one graph compiles to one `Pipeline` and one
    `TrainLoop` per stage, each taking `stage=pipeline.stage("sft")`. What the
    stages share is what makes it one run rather than three:

    * **one control channel** -- pause and stop work at any step of any stage;
      a stopped stage stops the rest;
    * **one step axis** -- stage two's first step is stage one's last plus one,
      so charts, events and observer schedules are continuous;
    * **one observer lifetime** -- observers start before the first stage and
      finish after the last (a W&B logger stays one W&B run);
    * **one status file**, which also lists every stage and its step range.

    Each stage keeps its own optimizer and schedule: warmup, lr decay,
    `eval_every` and `checkpoint_every` count from the stage's own step 1.

    `steps` (one count per stage, which the compiler always passes) lets the
    status show the whole run's length from step 1 -- `650/900` overall and
    `grpo 50/150` -- and lists the stages still to come as `pending`. Without
    it, the totals grow as each stage starts.
    """

    def __init__(
        self,
        stages: Sequence[str],
        *,
        steps: Sequence[int] | None = None,
        control: ControlFile | NullControl | None = None,
    ) -> None:
        if not stages:
            raise ValueError("a pipeline needs at least one stage")
        if len(set(stages)) != len(stages):
            raise ValueError(f"stage names must be unique: {list(stages)}")
        if steps is not None and len(steps) != len(stages):
            raise ValueError(f"{len(stages)} stages but {len(steps)} step counts")
        self.names = list(stages)
        self.planned = [int(s) for s in steps] if steps is not None else None
        self.control = control if control is not None else NullControl()
        self.step = 0
        """Global step reached so far; the next stage starts after it."""
        self.stopped = False
        self.run: RunContext | None = None
        """Shared by every stage once the first one has built it."""
        self.summary: list[dict[str, Any]] = []
        if self.planned is not None:
            end = 0
            for name, n in zip(self.names, self.planned, strict=True):
                self.summary.append(
                    {
                        "name": name,
                        "objective": None,
                        "start": end + 1,
                        "end": end + n,
                        "steps": n,
                        "status": "pending",
                    }
                )
                end += n

    def remaining_after(self, index: int) -> int:
        """Planned steps of the stages after `index` (0 when unknown)."""
        return sum(self.planned[index + 1 :]) if self.planned is not None else 0

    def stage(self, name: str) -> Stage:
        if name not in self.names:
            raise KeyError(f"no stage {name!r} in {self.names}")
        index = self.names.index(name)
        stage = Stage(self, name, index, last=index == len(self.names) - 1)
        if self.planned is not None:
            stage.info = self.summary[index]  # fill the pre-listed entry in place
        return stage


@dataclass(slots=True)
class Stage:
    """One stage's handle on its `Pipeline`. Passed to `TrainLoop(stage=...)`."""

    pipeline: Pipeline
    name: str
    index: int
    last: bool
    info: dict[str, Any] = field(default_factory=dict)


class TrainLoop:
    """Trains a model while streaming step events to observers."""

    def __init__(
        self,
        model: nn.Module,
        dataset: Any,
        *,
        steps: int = 2000,
        batch_size: int = 32,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        grad_clip: float = 1.0,
        warmup_steps: int = 100,
        eval_every: int = 250,
        checkpoint_every: int = 500,
        seed: int = 1337,
        device: str = "inherit",
        compile: bool = False,
        observers: Sequence[Observer] | None = None,
        control: ControlFile | NullControl | None = None,
        storage: Storage | None = None,
        log_every: int = 10,
        objective: Objective | None = None,
        stage: Stage | None = None,
    ) -> None:
        # "inherit" (the default) trains wherever the model already is, so
        # picking a GPU on the model node is enough. An explicit device wins.
        self.device = resolve_device(device, like=model)
        source = resolve_device("inherit", like=model)
        if device != "inherit" and source != self.device:
            print(
                f"[fresnel] moving model {source} -> {self.device} (trainer device)",
                flush=True,
            )
        torch.manual_seed(seed)

        self.model = model.to(self.device)
        self.dataset = dataset
        # The objective decides what a step computes (SFT, DPO, GRPO...); the
        # loop owns control, checkpoints and observers. See lib/objectives.py.
        self.objective: Objective = objective or LanguageModeling(batch_size)
        self.objective.bind(self.model, dataset, self.device)
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.grad_clip = grad_clip
        self.warmup_steps = min(warmup_steps, max(steps - 1, 0))
        self.eval_every = eval_every
        self.checkpoint_every = checkpoint_every
        self.log_every = max(1, log_every)

        # A stage takes its control channel and run context from the pipeline,
        # so every stage is the same run on disk and to observers.
        self.stage = stage
        if stage is not None:
            control = stage.pipeline.control
        self.control = control if control is not None else NullControl()
        self.run_id = self.control.run_id
        self.dirs = self.control.dirs
        self._offset = 0
        """Global step before this loop's step 1 (non-zero for later stages)."""

        config = {
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "device": self.device,
            "model": type(model).__name__,
            "params": sum(p.numel() for p in model.parameters()),
            **self.objective.describe(),
        }
        if stage is not None and stage.pipeline.run is not None:
            self.run = stage.pipeline.run
            self.run.config = {**self.run.config, **config, "stage": stage.name}
        else:
            if stage is not None:
                config = {**config, "stage": stage.name, "stages": stage.pipeline.names}
            self.run = RunContext(
                run_id=self.run_id,
                run_dir=self.dirs.root,
                storage=storage,
                config=config,
            )
            if stage is not None:
                stage.pipeline.run = self.run
        self.host = ObserverHost(observers, run=self.run)

        self.optimizer = self._build_optimizer(weight_decay)

        if compile:
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        self.step = 0
        self.stopped = False
        self._paused_seconds = 0.0
        self.hook_installs = 0
        self._last_loss: float | None = None
        """How many steps installed hooks. Lets tests assert the capture
        gating works without timing anything, which would be flaky."""
        self._activations: dict[str, torch.Tensor] = {}
        self._handles: list[Any] = []

    # -- setup ---------------------------------------------------------------

    def _build_optimizer(self, weight_decay: float) -> torch.optim.Optimizer:
        """AdamW with decay only on matrices.

        Biases, LayerNorm gains and embeddings are excluded, per GPT-2. Decaying
        a LayerNorm gain toward zero actively hurts.
        """
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "ln" in name or "emb" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=(0.9, 0.95),
        )

    def _lr_at(self, step: int) -> float:
        """Linear warmup then cosine decay to a tenth of peak."""
        if self.warmup_steps and step < self.warmup_steps:
            return self.lr * (step + 1) / self.warmup_steps
        span = max(1, self.steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps) / span)
        return self.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))

    # -- hook management -----------------------------------------------------

    def _install_hooks(self) -> None:
        """Attach forward hooks to every block, capturing its output.

        Called only on steps where a firing observer asked for activations, and
        torn down immediately afterwards. The cost is two registry operations per
        block per sampled step, which is far cheaper than keeping hooks live on
        every step of a long run.

        A hook that raises would propagate into the forward pass, so each one
        swallows its own exceptions -- the silent-failure invariant has to hold
        at the hook level too, not just around `on_step`.
        """
        layers = (
            self.model.layer_modules()
            if isinstance(self.model, Hookable)
            else list(self.model.named_modules())
        )

        def make_hook(name: str) -> Any:
            def hook(_module: nn.Module, _inp: Any, out: Any) -> None:
                try:
                    tensor = out[0] if isinstance(out, tuple) else out
                    self._activations[name] = tensor.detach()
                except Exception:
                    pass

            return hook

        self.hook_installs += 1
        for name, module in layers:
            self._handles.append(module.register_forward_hook(make_hook(name)))

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    # -- checkpointing -------------------------------------------------------

    def checkpoint(self, tag: str = "") -> Path:
        """Write a resumable checkpoint. Returns its path.

        Written to a temp file and renamed, so an interrupted save cannot leave a
        truncated checkpoint that looks valid.
        """
        self.dirs.checkpoints.mkdir(parents=True, exist_ok=True)
        label = tag or f"step{self.step:06d}"
        if self.stage is not None and not label.startswith("/"):
            label = f"{self.stage.name}_{label}"
        label = label.lstrip("/")  # "/final": the run-level name, unprefixed
        path = self.dirs.checkpoints / f"{label}.pt"
        tmp = path.with_suffix(".pt.tmp")

        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": dict(self.run.config),
                # Enough to rebuild the model and tokenizer with no graph:
                # `fresnel.models.from_checkpoint` and the Inspector read these.
                "model_class": type(self.model).__name__,
                "model_config": getattr(self.model, "config", dict)(),
                "vocab": getattr(self.dataset, "vocab", None),
                "dataset": repr(self.dataset),
                "run_id": self.run_id,
                "saved_at": time.time(),
            },
            tmp,
        )
        tmp.replace(path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = int(state.get("step", 0))

    # -- control -------------------------------------------------------------

    def _handle_control(self) -> bool:
        """Apply any pending command. Returns False if the run should stop.

        Every branch checkpoints before changing state, which is the invariant
        that makes a paused run immediately useful for evaluation.
        """
        pending = self.control.poll()
        if pending is None:
            return True
        command, _payload = pending

        if command is ControlCommand.CHECKPOINT:
            path = self.checkpoint()
            print(f"[fresnel] checkpoint -> {path}", flush=True)
            return True

        if command is ControlCommand.STOP:
            self.checkpoint("stopped")
            self._write_status(RunStatus.STOPPING, step=self.step)
            print("[fresnel] stopping", flush=True)
            return False

        if command in (ControlCommand.PAUSE_SAFE, ControlCommand.PAUSE_FORCE):
            path = self.checkpoint("paused")
            self._write_status(
                RunStatus.PAUSED,
                step=self.step,
                total_steps=self.total_steps,
                message=f"paused at step {self.step}",
                checkpoint=str(path),
            )
            print(f"[fresnel] paused at step {self.step} -> {path}", flush=True)

            # Block rather than exit: the model stays resident on the device, so
            # resuming is instant and the paused state can be inspected.
            # Paused time is excluded from throughput -- otherwise a run paused
            # for an hour reports a steps/s figure that says nothing about the
            # hardware.
            held_from = time.time()
            released, _ = self.control.wait_while_paused()
            self._paused_seconds += time.time() - held_from
            if released is ControlCommand.STOP:
                print("[fresnel] stopped while paused", flush=True)
                return False

            self._write_status(
                RunStatus.RUNNING, step=self.step, total_steps=self.total_steps
            )
            print("[fresnel] resumed", flush=True)

        return True

    # -- evaluation ----------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, batches: int = 10) -> float | None:
        if not hasattr(self.dataset, "batch"):
            return None
        was_training = self.model.training
        self.model.eval()
        total = 0.0
        counted = 0
        for _ in range(batches):
            x, y = self.dataset.batch(self.batch_size, split="val")
            _, loss = self.model(x.to(self.device), y.to(self.device))
            if loss is not None:
                total += float(loss)
                counted += 1
        if was_training:
            self.model.train()
        return total / counted if counted else None

    # -- the loop ------------------------------------------------------------

    @property
    def total_steps(self) -> int:
        """The run's last planned global step.

        For a stage that is the end of the whole pipeline when step counts were
        given (the compiled case), else the end of this stage.
        """
        later = (
            self.stage.pipeline.remaining_after(self.stage.index) if self.stage else 0
        )
        return self._offset + self.steps + later

    @property
    def _first(self) -> bool:
        return self.stage is None or self.stage.index == 0

    @property
    def _last(self) -> bool:
        return self.stage is None or self.stage.last

    def _write_status(self, status: RunStatus | str, **kwargs: Any) -> None:
        """`control.write_status`, plus which stage is running in a pipeline."""
        if self.stage is not None:
            kwargs.setdefault("stage", self.stage.name)
            kwargs.setdefault("stage_step", max(0, self.step - self._offset))
            kwargs.setdefault("stage_steps", self.steps)
            kwargs.setdefault("stages", self.stage.pipeline.summary)
        self.control.write_status(status, **kwargs)

    def start(self) -> TrainLoop:
        """Run training to completion, or until stopped.

        In a pipeline, a stage after a stopped one does nothing, and only the
        last stage (or a stopped one) ends the run: finishes observers, writes
        `final.pt` and a terminal status.
        """
        stage = self.stage
        if stage is not None:
            pipeline = stage.pipeline
            if pipeline.stopped:
                print(f"[fresnel] skipping stage {stage.name}: run stopped", flush=True)
                if stage.info:
                    stage.info["status"] = "skipped"
                self.stopped = True
                return self
            self._offset = pipeline.step
            self.step = self._offset
            planned = pipeline.planned is not None
            stage.info.update(
                name=stage.name,
                objective=self.objective.name,
                start=self._offset + 1,
                end=self._offset + self.steps,
                steps=self.steps,
                status="running",
            )
            if not planned:
                pipeline.summary.append(stage.info)

        # Before anything else, so a logger can publish its Storage onto the run
        # context. Artifact indexing and alerting both read `self.run.storage`,
        # and it is only populated once observers have started.
        if self._first:
            self.host.begin(self.run)

        if self.run.storage is not None:
            self.run.storage.record_run(
                self.run_id,
                status="running",
                total_steps=self.total_steps,
                config=self.run.config,
            )

        message = "training" if self.stage is None else f"stage {self.stage.name}"
        self._write_status(
            RunStatus.RUNNING,
            step=self.step,
            total_steps=self.total_steps,
            message=message,
        )
        if self._first:
            self._write_dataset_preview()
        self.model.train()

        params = sum(p.numel() for p in self.model.parameters())
        captures = ", ".join(sorted(str(c) for c in self.host.all_captures)) or "none"
        label = "" if self.stage is None else f" | stage {self.stage.name}"
        print(
            f"[fresnel] run {self.run_id}{label} | {params / 1e6:.2f}M params | "
            f"{self.steps} steps | device={self.device} | "
            f"{len(self.host)} observers | captures: {captures}",
            flush=True,
        )

        started = time.time()
        try:
            self._loop(started)
        except KeyboardInterrupt:
            print("\n[fresnel] interrupted; checkpointing", flush=True)
            self.checkpoint("interrupted")
            self._write_status(RunStatus.PAUSED, step=self.step)
            self.stopped = True
        except Exception as exc:
            self._write_status(
                RunStatus.FAILED, step=self.step, message=f"{type(exc).__name__}: {exc}"
            )
            if self.run.storage is not None:
                self.run.storage.set_run_status(self.run_id, "failed")
            raise
        finally:
            self._remove_hooks()
            if self._last or self.stopped:
                self.host.finish(self.run)
            if self.run.storage is not None:
                self.run.storage.flush()

        final = self.checkpoint("final")
        if stage is not None:
            stage.pipeline.step = self.step
            stage.pipeline.stopped = self.stopped
            stage.info["status"] = "stopped" if self.stopped else "done"
            stage.info["end"] = self.step

        elapsed = time.time() - started - self._paused_seconds
        done = self.step - self._offset
        print(
            f"[fresnel] {'stage ' + self.stage.name if self.stage else 'done'}: "
            f"{done} steps in {elapsed:.1f}s "
            f"({done / max(elapsed, 1e-9):.1f} steps/s) -> {final}",
            flush=True,
        )

        if stage is not None and not (stage.last or self.stopped):
            # More stages follow: the run is still running.
            self._write_status(
                RunStatus.RUNNING,
                step=self.step,
                total_steps=self.total_steps,
                loss=self._last_loss,
                message=f"stage {stage.name} done",
                checkpoint=str(final),
                device=self.device,
            )
            return self

        if self.stage is not None:
            # The run-level name `run:<id>` and `run:latest-*` resolve to.
            final = self.checkpoint("/final")
        status = RunStatus.STOPPED if self.stopped else RunStatus.FINISHED
        self._write_status(
            status,
            step=self.step,
            total_steps=self.total_steps,
            loss=self._last_loss,
            checkpoint=str(final),
            device=self.device,
        )
        if self.run.storage is not None:
            self.run.storage.set_run_status(self.run_id, str(status))
            self.run.storage.close()
        return self

    def _loop(self, started: float) -> None:
        # `local` drives this loop's own schedule (lr, objective, eval and
        # checkpoint cadence); `step` is the global step everything outside
        # sees. They are equal unless this loop is a later pipeline stage.
        for local in range(1, self.steps + 1):
            step = self._offset + local
            self.step = step

            if not self._handle_control():
                self.stopped = True
                return

            # Decide what this step needs *before* doing any work, so hooks are
            # installed only when something is actually going to read them.
            firing = self.host.firing(step)
            wanted = self.host.captures_for(firing)
            needs_hooks = bool(wanted & {Capture.ACTIVATIONS})

            self._activations.clear()

            for group in self.optimizer.param_groups:
                group["lr"] = self._lr_at(local)

            out = self.objective.step(self.model, local)
            loss = out.loss

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]

            grad_norm = None
            if self.grad_clip > 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                )

            self.optimizer.step()

            metrics: dict[str, float] = {"lr": self._lr_at(local), **out.metrics}
            if grad_norm is not None:
                metrics["grad_norm"] = grad_norm
            mem = memory_gb(self.device)
            if mem is not None:
                metrics["gpu_mem_gb"] = mem

            if self.eval_every and local % self.eval_every == 0:
                val = self.evaluate()
                if val is not None:
                    metrics["val_loss"] = val
                acc = task_accuracy(self.model, self.dataset)
                if acc is not None:
                    metrics["val_accuracy"] = acc

            event = StepEvent(
                run_id=self.run_id,
                step=step,
                wall_time=time.time(),
                loss=float(loss.detach()),
                metrics=metrics,
            )

            if out.samples:
                self._write_samples(step, out.samples)

            if firing:
                probe, logits = self._probe(out, needs_hooks)
                captures = self._collect(wanted, logits)
                event = self.host.dispatch(
                    event, model=self.model, batch=(probe, None), captures=captures
                )

            self._last_loss = event.loss

            if local % self.log_every == 0 or local == 1:
                self._print_step(event, started)

            if self.checkpoint_every and local % self.checkpoint_every == 0:
                self.checkpoint()

            self._write_status(
                RunStatus.RUNNING,
                step=step,
                total_steps=self.total_steps,
                loss=event.loss,
                device=self.device,
            )

    def _probe(
        self, out: ObjectiveOutput, needs_hooks: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one no-grad forward on the objective's probe batch for observers.

        Interp observers see a separate, small forward rather than the training
        forward. Objectives differ wildly in how many forwards a step makes (GRPO
        samples, scores and runs a reference model), so "the" training forward
        does not exist; a probe batch is the one shape every objective can give.
        Hooks live only for this forward.
        """
        probe = out.probe
        if probe is None:
            probe = self.dataset.batch(4, split="train")[0]
        probe = probe.to(self.device)
        if needs_hooks:
            self._install_hooks()
        try:
            with torch.no_grad():
                result = self.model(probe)
        finally:
            self._remove_hooks()
        logits = result[0] if isinstance(result, tuple) else result
        return probe, logits.detach()

    def _write_samples(self, step: int, samples: list[dict[str, Any]]) -> None:
        """Generations / preference pairs for the Training tab's table."""
        try:
            path = self.dirs.artifacts / f"samples_{step:06d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"step": step, "rows": samples}))
            if self.run.storage is not None:
                self.run.storage.log_artifact(
                    self.run_id,
                    step,
                    "samples",
                    path,
                    meta={"objective": self.objective.name},
                )
        except Exception as exc:  # never let a log write kill training
            print(f"[fresnel] could not write samples: {exc}", flush=True)

    def _write_dataset_preview(self) -> None:
        preview = getattr(self.dataset, "preview", None)
        if preview is None:
            return
        try:
            path = self.dirs.artifacts / "dataset.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(preview()))
            if self.run.storage is not None:
                self.run.storage.log_artifact(self.run_id, 0, "dataset", path, meta={})
        except Exception as exc:
            print(f"[fresnel] could not write dataset preview: {exc}", flush=True)

    def _collect(
        self, wanted: frozenset[Capture], logits: torch.Tensor
    ) -> dict[Capture, Any]:
        """Assemble exactly the captures that were asked for.

        Only activations cost anything to produce -- the rest are already in
        hand, and gating them is about not handing an observer tensors it never
        declared rather than about saving work.
        """
        out: dict[Capture, Any] = {}
        if Capture.LOSS in wanted:
            out[Capture.LOSS] = None  # already on the event
        if Capture.LOGITS in wanted:
            out[Capture.LOGITS] = logits.detach()
        if Capture.ACTIVATIONS in wanted:
            out[Capture.ACTIVATIONS] = dict(self._activations)
        if Capture.GRADIENTS in wanted:
            out[Capture.GRADIENTS] = {
                name: p.grad.detach()
                for name, p in self.model.named_parameters()
                if p.grad is not None
            }
        if Capture.WEIGHTS in wanted:
            out[Capture.WEIGHTS] = dict(self.model.named_parameters())
        if Capture.OPTIMIZER in wanted:
            out[Capture.OPTIMIZER] = self.optimizer.state_dict()
        return out

    def _print_step(self, event: StepEvent, started: float) -> None:
        elapsed = max(time.time() - started - self._paused_seconds, 1e-9)
        parts = [f"step {event.step:>6}/{self.total_steps}"]
        if self.stage is not None:
            parts.append(f"{self.stage.name} {event.step - self._offset}/{self.steps}")
        parts.append(f"loss {event.loss:.4f}")
        if "val_loss" in event.metrics:
            parts.append(f"val {event.metrics['val_loss']:.4f}")
        if "grad_norm" in event.metrics:
            parts.append(f"gnorm {event.metrics['grad_norm']:.3f}")
        parts.append(f"{(event.step - self._offset) / elapsed:.1f} it/s")
        print("[fresnel] " + " | ".join(parts), flush=True)


def loop(
    model: nn.Module,
    dataset: Any,
    **kwargs: Any,
) -> TrainLoop:
    """Build a `TrainLoop`. The factory the `train.loop` node wraps.

    Returns without starting, so the generated script reads
    `run = fresnel.train.loop(...)` then `run.start()` -- two lines that make the
    difference between configuring and launching visible.
    """
    return TrainLoop(model, dataset, **kwargs)


def sft(model: nn.Module, dataset: Any, **kwargs: Any) -> TrainLoop:
    """Supervised fine-tuning: next-token loss on the dataset's text.

    Identical to `loop`; the separate name makes the generated script say what
    the stage is.
    """
    return TrainLoop(model, dataset, **kwargs)


def dpo(
    model: nn.Module,
    dataset: Any,
    *,
    beta: float = 0.1,
    pairs_per_step: int = 16,
    sample_every: int = 10,
    **kwargs: Any,
) -> TrainLoop:
    """Direct Preference Optimization. `dataset` must provide `.pairs(n)`."""
    objective = DPO(beta=beta, pairs_per_step=pairs_per_step, sample_every=sample_every)
    return TrainLoop(model, dataset, objective=objective, **kwargs)


def grpo(
    model: nn.Module,
    dataset: Any,
    reward: Reward,
    reward_2: Reward | None = None,
    reward_3: Reward | None = None,
    *,
    group_size: int = 8,
    prompts_per_step: int = 4,
    beta: float = 0.04,
    temperature: float = 1.0,
    advantage: str = "group",
    sample_every: int = 10,
    **kwargs: Any,
) -> TrainLoop:
    """GRPO (or RLOO with `advantage="rloo"`). `dataset` must provide `.prompts(n)`.

    Rewards are separate arguments rather than a list so each one is its own
    wire on the canvas.
    """
    rewards = [r for r in (reward, reward_2, reward_3) if r is not None]
    objective = GRPO(
        rewards,
        group_size=group_size,
        prompts_per_step=prompts_per_step,
        beta=beta,
        temperature=temperature,
        advantage=advantage,
        sample_every=sample_every,
    )
    return TrainLoop(model, dataset, objective=objective, **kwargs)

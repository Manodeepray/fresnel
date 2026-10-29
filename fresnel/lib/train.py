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

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fresnel.lib.models import Hookable, resolve_device
from fresnel.runtime.control import (
    ControlCommand,
    ControlFile,
    NullControl,
    RunStatus,
)
from fresnel.runtime.events import Capture, Observer, RunContext, StepEvent
from fresnel.runtime.observer import ObserverHost
from fresnel.runtime.storage import Storage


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
        device: str = "cpu",
        compile: bool = False,
        observers: Sequence[Observer] | None = None,
        control: ControlFile | NullControl | None = None,
        storage: Storage | None = None,
        log_every: int = 10,
    ) -> None:
        self.device = resolve_device(device)
        torch.manual_seed(seed)

        self.model = model.to(self.device)
        self.dataset = dataset
        self.steps = steps
        self.batch_size = batch_size
        self.lr = lr
        self.grad_clip = grad_clip
        self.warmup_steps = min(warmup_steps, max(steps - 1, 0))
        self.eval_every = eval_every
        self.checkpoint_every = checkpoint_every
        self.log_every = max(1, log_every)

        self.control = control if control is not None else NullControl()
        self.run_id = self.control.run_id
        self.dirs = self.control.dirs

        self.run = RunContext(
            run_id=self.run_id,
            run_dir=self.dirs.root,
            storage=storage,
            config={
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "device": self.device,
                "model": type(model).__name__,
                "params": sum(p.numel() for p in model.parameters()),
            },
        )
        self.host = ObserverHost(observers, run=self.run)

        self.optimizer = self._build_optimizer(weight_decay)

        if compile:
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        self.step = 0
        self.stopped = False
        self._paused_seconds = 0.0
        self.hook_installs = 0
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
        path = self.dirs.checkpoints / f"{label}.pt"
        tmp = path.with_suffix(".pt.tmp")

        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": dict(self.run.config),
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
            self.control.write_status(RunStatus.STOPPING, step=self.step)
            print("[fresnel] stopping", flush=True)
            return False

        if command in (ControlCommand.PAUSE_SAFE, ControlCommand.PAUSE_FORCE):
            path = self.checkpoint("paused")
            self.control.write_status(
                RunStatus.PAUSED,
                step=self.step,
                total_steps=self.steps,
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

            self.control.write_status(
                RunStatus.RUNNING, step=self.step, total_steps=self.steps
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

    def start(self) -> TrainLoop:
        """Run training to completion, or until stopped."""
        # Before anything else, so a logger can publish its Storage onto the run
        # context. Artifact indexing and alerting both read `self.run.storage`,
        # and it is only populated once observers have started.
        self.host.begin(self.run)

        if self.run.storage is not None:
            self.run.storage.record_run(
                self.run_id,
                status="running",
                total_steps=self.steps,
                config=self.run.config,
            )

        self.control.write_status(
            RunStatus.RUNNING, step=0, total_steps=self.steps, message="training"
        )
        self.model.train()

        params = sum(p.numel() for p in self.model.parameters())
        captures = ", ".join(sorted(str(c) for c in self.host.all_captures)) or "none"
        print(
            f"[fresnel] run {self.run_id} | {params / 1e6:.2f}M params | "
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
            self.control.write_status(RunStatus.PAUSED, step=self.step)
            self.stopped = True
        except Exception as exc:
            self.control.write_status(
                RunStatus.FAILED, step=self.step, message=f"{type(exc).__name__}: {exc}"
            )
            if self.run.storage is not None:
                self.run.storage.set_run_status(self.run_id, "failed")
            raise
        finally:
            self._remove_hooks()
            self.host.finish(self.run)
            if self.run.storage is not None:
                self.run.storage.flush()

        final = self.checkpoint("final")
        status = RunStatus.STOPPED if self.stopped else RunStatus.FINISHED
        self.control.write_status(
            status, step=self.step, total_steps=self.steps, checkpoint=str(final)
        )
        if self.run.storage is not None:
            self.run.storage.set_run_status(self.run_id, str(status))
            self.run.storage.close()

        elapsed = time.time() - started - self._paused_seconds
        print(
            f"[fresnel] done: {self.step} steps in {elapsed:.1f}s "
            f"({self.step / max(elapsed, 1e-9):.1f} steps/s) -> {final}",
            flush=True,
        )
        return self

    def _loop(self, started: float) -> None:
        for step in range(1, self.steps + 1):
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
            if needs_hooks:
                self._install_hooks()

            for group in self.optimizer.param_groups:
                group["lr"] = self._lr_at(step)

            x, y = self.dataset.batch(self.batch_size, split="train")
            x, y = x.to(self.device), y.to(self.device)

            logits, loss = self.model(x, y)
            if loss is None:
                raise RuntimeError("model returned no loss; targets were provided")

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            grad_norm = None
            if self.grad_clip > 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                )

            self.optimizer.step()
            self._remove_hooks()

            metrics: dict[str, float] = {"lr": self._lr_at(step)}
            if grad_norm is not None:
                metrics["grad_norm"] = grad_norm

            if self.eval_every and step % self.eval_every == 0:
                val = self.evaluate()
                if val is not None:
                    metrics["val_loss"] = val

            event = StepEvent(
                run_id=self.run_id,
                step=step,
                wall_time=time.time(),
                loss=float(loss.detach()),
                metrics=metrics,
            )

            if firing:
                captures = self._collect(wanted, logits)
                event = self.host.dispatch(
                    event, model=self.model, batch=(x, y), captures=captures
                )

            if step % self.log_every == 0 or step == 1:
                self._print_step(event, started)

            if self.checkpoint_every and step % self.checkpoint_every == 0:
                self.checkpoint()

            self.control.write_status(
                RunStatus.RUNNING,
                step=step,
                total_steps=self.steps,
                loss=event.loss,
            )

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
        parts = [f"step {event.step:>6}/{self.steps}", f"loss {event.loss:.4f}"]
        if "val_loss" in event.metrics:
            parts.append(f"val {event.metrics['val_loss']:.4f}")
        if "grad_norm" in event.metrics:
            parts.append(f"gnorm {event.metrics['grad_norm']:.3f}")
        parts.append(f"{event.step / elapsed:.1f} it/s")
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

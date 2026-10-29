"""The logit lens.

Projects each layer's residual stream through the model's unembedding matrix, to
see what the model *would* predict if it stopped at that layer. It works because
a pre-norm transformer's residual stream is an additive accumulator: every block
writes into the same space, so an intermediate hidden state is directly
comparable to the final one, and the output head is a meaningful way to read it.

Two honest caveats, because this is the one interp tool v1 ships and trusting it
blindly is the likeliest way to waste a week:

* The naive lens is **unreliable on many architectures**. Intermediate states
  are not perfectly calibrated to the unembedding, and the mismatch grows with
  depth. Belrose et al.'s Tuned Lens trains an affine probe per layer to correct
  exactly this. If early layers look like noise, suspect the method before the
  model.
* Weight tying makes the reading cleaner here. Without it the head has learned
  its own basis and intermediate projections are harder to interpret.

Originally nostalgebraist (2020); residual-stream framing from Elhage et al.,
*A Mathematical Framework for Transformer Circuits* (2021).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from fresnel.runtime.events import BaseObserver, Capture, RunContext, StepContext
from fresnel.runtime.storage import write_npy


class LogitLens(BaseObserver):
    """Decode every layer's residual stream through the unembedding."""

    requires = frozenset({Capture.ACTIVATIONS, Capture.LOGITS})

    def __init__(
        self,
        every: int = 50,
        top_k: int = 5,
        position: int = -1,
        layers: str = "all",
        save_artifacts: bool = True,
    ) -> None:
        super().__init__(every=every)
        self.top_k = top_k
        self.position = position
        self.layers = layers
        self.save_artifacts = save_artifacts
        self.history: list[dict[str, Any]] = []

    # -- layer selection -----------------------------------------------------

    def _select(self, names: list[str]) -> list[str]:
        if self.layers == "even":
            return names[::2]
        if self.layers == "last_half":
            return names[len(names) // 2 :]
        return names

    # -- the observer hook ---------------------------------------------------

    def on_step(self, ctx: StepContext) -> Mapping[str, float] | None:
        activations: dict[str, torch.Tensor] = ctx.capture(Capture.ACTIVATIONS)
        final_logits: torch.Tensor = ctx.capture(Capture.LOGITS)
        if not activations:
            return None

        unembed = _find_unembed(ctx.model)
        final_norm = _find_final_norm(ctx.model)
        if unembed is None:
            return None

        names = self._select(sorted(activations, key=_layer_index))
        final_pred = final_logits[0, self.position].argmax().item()

        grid: list[list[int]] = []
        agreements: list[float] = []
        entropies: list[float] = []
        rows: list[dict[str, Any]] = []

        with torch.no_grad():
            for name in names:
                hidden = activations[name]
                if hidden.ndim != 3:
                    continue

                vec = hidden[0, self.position]

                # Apply the final norm before unembedding. Skipping it is a
                # common mistake: the head was trained on normalized input, so
                # feeding it a raw residual gives logits at the wrong scale and
                # makes early layers look far worse than they are.
                if final_norm is not None:
                    vec = final_norm(vec)

                logits = unembed(vec)
                probs = torch.softmax(logits.float(), dim=-1)
                top = torch.topk(logits, min(self.top_k, logits.numel()))

                grid.append([int(i) for i in top.indices.tolist()])
                agreements.append(float(int(top.indices[0]) == final_pred))
                entropies.append(
                    float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
                )
                rows.append(
                    {
                        "layer": name,
                        "top_tokens": [int(i) for i in top.indices.tolist()],
                        "top_logits": [float(v) for v in top.values.tolist()],
                        "agrees_with_final": agreements[-1] == 1.0,
                        "entropy": entropies[-1],
                    }
                )

        if not rows:
            return None

        record = {"step": ctx.step, "final_pred": int(final_pred), "layers": rows}
        self.history.append(record)

        if self.save_artifacts and ctx.run is not None:
            self._write(ctx.run, ctx.step, grid, entropies)

        # Scalars go back as metrics; the grid went to disk. The one number worth
        # watching live is how early the final prediction stabilizes -- that is
        # the depth at which this token's answer is decided.
        return {
            "lens/agreement_mean": sum(agreements) / len(agreements),
            "lens/entropy_final_layer": entropies[-1],
            "lens/entropy_first_layer": entropies[0],
            "lens/converged_layer": float(_first_agreeing(agreements)),
        }

    def _write(
        self,
        run: RunContext,
        step: int,
        grid: list[list[int]],
        entropies: list[float],
    ) -> None:
        artifacts = run.run_dir / "artifacts"
        path = write_npy(artifacts / f"logit_lens_{step:06d}.npy", grid)
        if run.storage is not None:
            run.storage.log_artifact(
                run.run_id,
                step,
                "logit_lens",
                path,
                meta={"layers": len(grid), "top_k": self.top_k, "entropies": entropies},
            )

    def on_run_end(self, ctx: RunContext) -> None:
        return None


def _layer_index(name: str) -> tuple[int, str]:
    """Sort `blocks.10` after `blocks.9`, not before it.

    Lexicographic sorting of layer names is a classic off-by-depth bug: it puts
    layer 10 between 1 and 2 and quietly scrambles every depth-ordered plot.
    """
    for part in reversed(name.split(".")):
        if part.isdigit():
            return (int(part), name)
    return (0, name)


def _first_agreeing(agreements: list[float]) -> int:
    for i, a in enumerate(agreements):
        if a == 1.0:
            return i
    return len(agreements)


def _find_unembed(model: Any) -> Any:
    for attr in ("head", "lm_head", "unembed", "output"):
        module = getattr(model, attr, None)
        if module is not None and hasattr(module, "weight"):
            return module
    return None


def _find_final_norm(model: Any) -> Any:
    for attr in ("ln_f", "final_norm", "norm", "ln_final"):
        module = getattr(model, attr, None)
        if module is not None:
            return module
    return None

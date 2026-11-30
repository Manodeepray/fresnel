"""Run one weight-space edit program in its own process.

    python -m fresnel.runtime.wsp_worker <edit_dir>

Started by `fresnel.runtime.wsp.run_program`; never imported by it. Reads
`<edit_dir>/wsp/job.json`, imports `<edit_dir>/wsp/program.py`, calls its
`edit(ctx)` on a copy of the base model, then writes `checkpoints/edited.pt`
and `wsp/result.json`. A crash, a budget overrun or a timeout leaves the
base checkpoint untouched: this process only ever reads it.

The program gets training-split examples only (the parent picks them); the
held-out split is scored by the parent after this process exits.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fresnel.lib.inspector.model import adapt
from fresnel.lib.wsp import Budget, BudgetExceeded, save_edited


class Ctx:
    """What an edit program gets. Every forward pass of `model` or `base`
    (one per sequence in a batch) is charged to `budget`; going over raises
    `BudgetExceeded` before the pass runs."""

    def __init__(
        self,
        model: nn.Module,
        base: nn.Module,
        budget: Budget,
        examples: list[dict[str, str]],
        goal: str,
        max_answer_len: int,
    ) -> None:
        self.model = model
        """The copy to edit in place. Whatever its weights are when `edit`
        returns is the edit."""
        self.base = base
        """The unedited model, for comparison. Do not modify it."""
        self.budget = budget
        self.examples = examples
        """Training-split `{"prompt", "answer"}` pairs (never the held-out split)."""
        self.goal = goal
        self.max_answer_len = max_answer_len
        self.report: dict[str, Any] = {}
        """Anything JSON-serialisable the program wants shown with the result."""
        self._notes: list[str] = []

    @property
    def adapter(self) -> Any:
        """`fresnel.inspector` adapter for `model` (hooks, write matrices, run)."""
        return adapt(self.model)

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in adapt(self.model).encode(text)[0]]

    def decode(self, ids: Any) -> str:
        vocab = adapt(self.model).vocab or []
        return "".join(vocab[int(i)] for i in ids if 0 <= int(i) < len(vocab))

    @torch.no_grad()
    def answers(self, prompts: list[str], model: nn.Module | None = None) -> list[str]:
        """Greedy answers (first line) from `model` (default: the edited copy)."""
        from fresnel.lib.objectives import sample

        m = model if model is not None else self.model
        m.eval()
        device = next(m.parameters()).device
        out: dict[int, str] = {}
        by_len: dict[int, list[int]] = {}
        enc = [self.encode(p) for p in prompts]
        for i, ids in enumerate(enc):
            by_len.setdefault(len(ids), []).append(i)
        for idx in by_len.values():
            x = torch.tensor([enc[i] for i in idx], device=device)
            got = sample(m, x, self.max_answer_len, temperature=0)
            for i, row in zip(idx, got.tolist(), strict=True):
                out[i] = self.decode(row).split("\n", 1)[0]
        return [out[i] for i in range(len(prompts))]

    def note(self, text: str) -> None:
        """A line of reasoning to keep with the attempt."""
        self._notes.append(str(text))


def _meter(model: nn.Module, budget: Budget) -> None:
    def pre(_m: nn.Module, args: tuple[Any, ...]) -> None:
        x = args[0] if args else None
        budget.spend(int(x.shape[0]) if isinstance(x, torch.Tensor) and x.dim() else 1)

    model.register_forward_pre_hook(pre)


def _load_program(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("wsp_program", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "edit", None)):
        raise TypeError("the program must define `def edit(ctx)`")
    return module


def main(edit_dir: str) -> int:
    root = Path(edit_dir)
    job = json.loads((root / "wsp" / "job.json").read_text())
    started = time.time()
    budget = Budget(int(job["budget"]))
    result: dict[str, Any] = {"ok": False}
    ctx: Ctx | None = None
    try:
        from fresnel.lib.models import from_checkpoint

        torch.manual_seed(int(job.get("seed", 0)))
        base = from_checkpoint(job["base_path"], device=job.get("device", "cpu")).eval()
        model = copy.deepcopy(base)
        for p in base.parameters():
            p.requires_grad_(False)
        _meter(base, budget)
        _meter(model, budget)
        ctx = Ctx(
            model,
            base,
            budget,
            job.get("examples", []),
            job.get("goal", ""),
            int(job.get("max_answer_len", 8)),
        )
        program = _load_program(root / "wsp" / "program.py")
        with torch.no_grad():
            returned = program.edit(ctx)
        if isinstance(returned, dict):
            ctx.report.update(returned)
        save_edited(
            model, job["base_path"], root / "checkpoints" / "edited.pt", goal=ctx.goal
        )
        result = {"ok": True}
    except BudgetExceeded as exc:
        result = {"ok": False, "error": str(exc), "kind": "budget"}
    except Exception as exc:
        tb = traceback.format_exc().splitlines()
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "kind": "error",
            "traceback": "\n".join(tb[-12:]),
        }
    result["passes"] = budget.used
    result["budget"] = budget.limit
    result["seconds"] = round(time.time() - started, 2)
    if ctx is not None:
        result["notes"] = ctx._notes
        try:
            json.dumps(ctx.report)
            result["report"] = ctx.report
        except (TypeError, ValueError):
            result["report"] = {"error": "report was not JSON-serialisable"}
    (root / "wsp" / "result.json").write_text(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

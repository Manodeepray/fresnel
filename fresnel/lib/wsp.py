"""Weight-space programming (WSP): change what a model does by editing its
weights directly, with no gradient descent and no training loop.

This module is a toolbox of primitives for edit programs (an edit program is
any `def edit(ctx)`, run by `fresnel.runtime.wsp`). `contrast_rank1` chains
them into one recipe, the starter template's (ROADMAP Phase 9):

1. **Capture** (`capture`): run two prompt sets through the model, ``positive``
   (shows the behaviour to remove) and ``negative`` (does not). Record, at one
   token position, the residual stream right after each edited layer and the
   *input* of that layer's write matrix (one number per column).
2. **Direction** (`contrast_direction`): ``u`` = normalised difference of the
   two sets' mean residual streams. It is the behaviour's direction, if there
   is one; ``accuracy`` says how well projecting onto ``u`` separates the sets.
3. **Locate** (`score_columns`): column ``j`` of a write matrix ``W`` adds
   ``x_j * W[:, j]`` to the stream. Its push along ``u`` is ``p_j = u . W[:, j]``,
   and its share of the positive-vs-negative gap along ``u`` is
   ``s_j = (mean x_pos - mean x_neg)_j * p_j``. Keep the top-``k`` columns by ``s``.
4. **Edit** (`rank1_delta`): ``dW = -alpha * u c^T`` with ``c_j = p_j`` on the kept
   columns and 0 elsewhere. ``alpha = 1`` removes those columns' ``u`` component
   exactly (project out); ``alpha < 0`` amplifies it. Rank one, by construction.
5. **Apply** (`apply_deltas`): on a *copy*. The base model is never modified,
   and every edit is undone by subtracting its stored ``dW``.

`Budget` caps forward passes; the runtime enforces it, not the caller.
Evaluation (`heldout_eval`) uses problems the edit never saw.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fresnel.lib.inspector.directions import _best_threshold_accuracy
from fresnel.lib.inspector.model import adapt

MATRICES = ("mlp_out", "attn_out")
Site = tuple[int, str]  # (layer, matrix)


class BudgetExceeded(RuntimeError):
    """The program asked for more forward passes than it was given."""


@dataclass
class Budget:
    """A forward-pass allowance. `spend` raises before the pass, never after."""

    limit: int
    used: int = 0

    def spend(self, n: int = 1) -> None:
        if self.used + n > self.limit:
            raise BudgetExceeded(
                f"forward-pass budget exhausted: {self.used} of {self.limit} used, "
                f"{n} more needed"
            )
        self.used += n


@dataclass
class Capture:
    """Per site: residual stream after the layer and the write matrix's input,
    one row per prompt (both at the captured position)."""

    resid: dict[Site, torch.Tensor] = field(default_factory=dict)
    inputs: dict[Site, torch.Tensor] = field(default_factory=dict)


def _check_site(ad: Any, layer: int, matrix: str) -> None:
    if matrix not in MATRICES:
        raise ValueError(f"matrix must be one of {MATRICES}, not {matrix!r}")
    if not 0 <= layer < ad.n_layers:
        raise ValueError(f"layer must be in 0..{ad.n_layers - 1}, not {layer}")


@torch.no_grad()
def capture(
    model: Any,
    texts: list[str],
    sites: list[Site],
    position: int = -1,
    budget: Budget | None = None,
) -> Capture:
    """One forward pass per text, recording every site at once."""
    ad = adapt(model)
    ad.model.eval()
    for layer, matrix in sites:
        _check_site(ad, layer, matrix)
    grabbed: dict[Site, torch.Tensor] = {}
    handles = []
    for site in dict.fromkeys(sites):
        module = ad.write_modules(site[0])[site[1]]

        def pre(_m: nn.Module, args: tuple[Any, ...], site: Site = site) -> None:
            grabbed[site] = args[0].detach()

        handles.append(module.register_forward_pre_hook(pre))
    rows: dict[Site, tuple[list[torch.Tensor], list[torch.Tensor]]] = {
        s: ([], []) for s in sites
    }
    try:
        for text in texts:
            if budget is not None:
                budget.spend(1)
            resid = ad.run(ad.encode(text)).resid()
            for site, (rs, xs) in rows.items():
                rs.append(resid[site[0] + 1][0, position].float())
                x = grabbed[site]
                xs.append(x.reshape(x.shape[0], x.shape[1], -1)[0, position].float())
    finally:
        for h in handles:
            h.remove()
    out = Capture()
    for site, (rs, xs) in rows.items():
        out.resid[site] = torch.stack(rs)
        out.inputs[site] = torch.stack(xs)
    return out


def contrast_direction(pos: torch.Tensor, neg: torch.Tensor) -> dict[str, Any]:
    """Unit difference-of-means direction and how well it separates the sets."""
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("need at least two prompts in each set")
    d = pos.mean(0) - neg.mean(0)
    u = d / (d.norm() + 1e-8)
    pp, nn_ = pos @ u, neg @ u
    spread = torch.cat([pp, nn_]).std() + 1e-8
    return {
        "direction": u,
        "accuracy": round(_best_threshold_accuracy(pp, nn_), 4),
        "separation": round(float((pp.mean() - nn_.mean()) / spread), 4),
        "gap": round(float(pp.mean() - nn_.mean()), 6),
    }


def score_columns(
    model: Any,
    layer: int,
    matrix: str,
    u: torch.Tensor,
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    k: int = 16,
) -> dict[str, Any]:
    """Rank columns of the write matrix by their share of the gap along `u`."""
    ad = adapt(model)
    _check_site(ad, layer, matrix)
    w = ad.write_matrices(layer)[matrix].detach().float()  # [d_model, n_cols]
    p = u.to(w.device) @ w
    s = (x_pos.mean(0) - x_neg.mean(0)).to(w.device) * p
    k = max(1, min(int(k), s.numel()))
    top = s.topk(k).indices
    positive = float(s.clamp(min=0).sum())
    return {
        "columns": sorted(int(i) for i in top),
        "push": p,
        "scores": s,
        "coverage": round(float(s[top].clamp(min=0).sum()) / positive, 4)
        if positive > 0
        else 0.0,
        "n_columns": int(s.numel()),
    }


def _param_name(model: nn.Module, param: torch.Tensor) -> str:
    for name, q in model.named_parameters():
        if q is param:
            return name
    raise KeyError("write matrix is not a parameter of the model")


def rank1_delta(
    model: Any,
    layer: int,
    matrix: str,
    u: torch.Tensor,
    columns: list[int],
    alpha: float = 1.0,
) -> dict[str, torch.Tensor]:
    """`{param_name: dW}` for one rank-1 edit (see the module docstring)."""
    ad = adapt(model)
    _check_site(ad, layer, matrix)
    weight = ad.write_modules(layer)[matrix].weight
    w = weight.detach().float()
    u = u.to(w.device).float()
    p = u @ w
    c = torch.zeros_like(p)
    idx = torch.as_tensor(columns, dtype=torch.long, device=w.device)
    c[idx] = p[idx]
    delta = -float(alpha) * torch.outer(u, c)
    return {_param_name(ad.model, weight): delta.to(weight.dtype)}


@torch.no_grad()
def apply_deltas(model: Any, deltas: dict[str, torch.Tensor], sign: float = 1.0) -> Any:
    """A copy of `model` with `sign * dW` added. `sign=-1` reverts an edit."""
    base = adapt(model).model
    edited = copy.deepcopy(base)
    params = dict(edited.named_parameters())
    for name, dw in deltas.items():
        params[name].add_(sign * dw.to(params[name].device, params[name].dtype))
    return edited.eval()


def contrast_rank1(
    model: Any,
    positive: list[str],
    negative: list[str],
    edits: list[dict[str, Any]],
    position: int = -1,
    budget: Budget | None = None,
) -> dict[str, Any]:
    """The whole edit: capture once, then direction -> columns -> dW per site.

    `edits`: `[{"layer": 1, "matrix": "mlp_out", "k": 16, "alpha": 1.0}, ...]`.
    Returns the edited copy, the deltas, and one report row per edit.
    """
    sites: list[Site] = [
        (int(e["layer"]), str(e.get("matrix", "mlp_out"))) for e in edits
    ]
    pos = capture(model, positive, sites, position, budget)
    neg = capture(model, negative, sites, position, budget)
    deltas: dict[str, torch.Tensor] = {}
    steps = []
    for e, site in zip(edits, sites, strict=True):
        direction = contrast_direction(pos.resid[site], neg.resid[site])
        u = direction["direction"]
        cols = score_columns(
            model, *site, u, pos.inputs[site], neg.inputs[site], k=int(e.get("k", 16))
        )
        alpha = float(e.get("alpha", 1.0))
        delta = rank1_delta(model, *site, u, cols["columns"], alpha)
        for name, dw in delta.items():
            deltas[name] = deltas[name] + dw if name in deltas else dw
        steps.append(
            {
                "layer": site[0],
                "matrix": site[1],
                "k": len(cols["columns"]),
                "alpha": alpha,
                "param": next(iter(delta)),
                "accuracy": direction["accuracy"],
                "separation": direction["separation"],
                "gap": direction["gap"],
                "columns": cols["columns"],
                "column_scores": [
                    round(float(cols["scores"][j]), 6) for j in cols["columns"]
                ],
                "coverage": cols["coverage"],
                "n_columns": cols["n_columns"],
                "dw_fro": round(float(next(iter(delta.values())).norm()), 6),
                "direction": [round(float(v), 6) for v in u],
            }
        )
    return {
        "edited": apply_deltas(model, deltas),
        "deltas": deltas,
        "steps": steps,
        "passes": budget.used if budget is not None else len(positive) + len(negative),
    }


@torch.no_grad()
def projection_trace(model: Any, text: str, layer: int, u: Any) -> list[float]:
    """Per token: the residual stream after `layer` projected onto `u`."""
    ad = adapt(model)
    resid = ad.run(ad.encode(text)).resid()[layer + 1][0].float()
    d = torch.as_tensor(u, dtype=torch.float, device=resid.device)
    return [round(float(v), 4) for v in resid @ (d / (d.norm() + 1e-8))]


@torch.no_grad()
def heldout_eval(base: Any, edited: Any, task: Any, n: int = 200) -> dict[str, Any]:
    """Base vs edited on the task's held-out split (deterministic, greedy).

    Uses the first `n` validation problems, which no edit step ever sees, so a
    gain here is not selection on the probe set. Also reports the mean KL from
    base to edited next-token distributions at the answer's first token (how
    much else the edit disturbed). None for datasets without held-out problems.
    """
    if not hasattr(task, "val_problems"):
        return {"available": False}
    from fresnel.lib.objectives import _logits, sample

    mb, me = adapt(base).model, adapt(edited).model
    device = next(mb.parameters()).device
    problems = task.val_problems[: max(1, int(n))]
    prompts = [task.prompt_of(a, b) for a, b in problems]
    answers = [task.answer_of(a, b) for a, b in problems]
    ids = torch.tensor([task.encode(p) for p in prompts], device=device)

    def answer(model: nn.Module) -> list[str]:
        out = sample(model, ids, task.max_answer_len, temperature=0)
        return [task.decode(r).split("\n", 1)[0] for r in out.tolist()]

    got_b, got_e = answer(mb), answer(me)
    lb = torch.log_softmax(_logits(mb, ids)[:, -1].float(), -1)
    le = torch.log_softmax(_logits(me, ids)[:, -1].float(), -1)
    kl = float((lb.exp() * (lb - le)).sum(-1).mean())
    rows = [
        {"prompt": p, "expected": a, "base": b, "edited": e}
        for p, a, b, e in zip(prompts, answers, got_b, got_e, strict=True)
    ]
    return {
        "available": True,
        "n": len(rows),
        "base_accuracy": round(
            sum(r["base"] == r["expected"] for r in rows) / len(rows), 4
        ),
        "edited_accuracy": round(
            sum(r["edited"] == r["expected"] for r in rows) / len(rows), 4
        ),
        "changed": sum(r["base"] != r["edited"] for r in rows),
        "kl_base_to_edit": round(kl, 6),
        "rows": rows,
    }


def save_edited(
    model: Any, base_checkpoint: str | Path, path: str | Path, **meta: Any
) -> Path:
    """Write the edited model as a FRESNEL checkpoint (the base's config, vocab
    and metadata, new weights). The base file is only read."""
    from fresnel.lib.models import load_checkpoint_state

    state = load_checkpoint_state(str(base_checkpoint), device="cpu")
    state["model"] = {
        k: v.detach().cpu() for k, v in adapt(model).model.state_dict().items()
    }
    state["wsp"] = meta
    state.pop("optimizer", None)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out)
    return out

"""View 1 -- logit lens and tuned lens: what each layer would predict.

Logit lens (nostalgebraist, 2020): take the residual stream after layer l and
push it straight through the final norm and unembedding, as if the model
stopped there. Read across layers, it shows *where in depth* a prediction forms.

It is unreliable when intermediate layers live in a different basis from the
final one. The tuned lens (Belrose et al., 2023) fixes that by learning one
affine "translator" per layer, `h -> h + A h + b`, trained so the lens output
matches the model's final distribution (minimise KL). `fit_tuned_lens` does that
here in a few hundred CPU steps for a small model.

Output shape (both lenses), JSON-ready:

    {"tokens": [...], "layers": ["embed", "L0", ...],
     "top":   [layer][pos] -> [[token, prob], ...top_k],
     "target_prob": [layer][pos] -> p(actual next token) or None at the last pos,
     "entropy": [layer][pos]}
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from fresnel.lib.inspector.model import NanoGPTAdapter, adapt


class TunedLens(nn.Module):
    """One affine translator per residual-stream layer (embed + every block)."""

    def __init__(self, n_points: int, d_model: int) -> None:
        super().__init__()
        self.translators = nn.ModuleList(
            [nn.Linear(d_model, d_model) for _ in range(n_points)]
        )
        for t in self.translators:
            nn.init.zeros_(t.weight)  # type: ignore[arg-type]  # start as the identity map: h + 0
            nn.init.zeros_(t.bias)  # type: ignore[arg-type]

    def forward(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        return h + self.translators[layer](h)  # type: ignore[no-any-return]


def _decode(
    ad: NanoGPTAdapter,
    tokens: torch.Tensor,
    resids: list[torch.Tensor],
    top_k: int,
    lens: TunedLens | None,
) -> dict[str, Any]:
    ids = tokens[0].tolist()
    top_rows: list[list[list[list[Any]]]] = []
    target_rows: list[list[float | None]] = []
    ent_rows: list[list[float]] = []
    with torch.no_grad():
        for layer, h in enumerate(resids):
            if lens is not None and layer < len(resids) - 1:
                h = lens(layer, h)
            probs = torch.softmax(ad.unembed(h)[0].float(), dim=-1)  # [T, V]
            vals, idx = probs.topk(min(top_k, probs.size(-1)), dim=-1)
            top_rows.append(
                [
                    [
                        [ad.token_str(int(i)), round(float(v), 4)]
                        for v, i in zip(vr, ir, strict=True)
                    ]
                    for vr, ir in zip(vals, idx, strict=True)
                ]
            )
            target_rows.append(
                [
                    round(float(probs[t, ids[t + 1]]), 4) if t + 1 < len(ids) else None
                    for t in range(len(ids))
                ]
            )
            ent = -(probs * torch.log(probs + 1e-12)).sum(-1)
            ent_rows.append([round(float(e), 4) for e in ent])
    n = len(resids) - 1
    return {
        "tokens": [ad.token_str(i) for i in ids],
        "layers": ["embed"] + [f"L{i}" for i in range(n - 1)] + [f"L{n - 1} (final)"],
        "top": top_rows,
        "target_prob": target_rows,
        "entropy": ent_rows,
    }


def logit_lens(model: Any, text: str, top_k: int = 5) -> dict[str, Any]:
    """Decode every layer's residual stream through the unembedding."""
    ad = adapt(model)
    tokens = ad.encode(text)
    cache = ad.run(tokens)
    return {"kind": "logit", **_decode(ad, tokens, cache.resid(), top_k, None)}


def tuned_lens(
    model: Any, text: str, lens: TunedLens, top_k: int = 5
) -> dict[str, Any]:
    """Like `logit_lens`, but each layer passes through its learned translator first."""
    ad = adapt(model)
    tokens = ad.encode(text)
    cache = ad.run(tokens)
    return {"kind": "tuned", **_decode(ad, tokens, cache.resid(), top_k, lens)}


def fit_tuned_lens(
    model: Any,
    texts: list[str],
    steps: int = 200,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[TunedLens, list[float]]:
    """Train tuned-lens translators on `texts`. Returns (lens, loss curve).

    Loss is KL(final distribution || lens distribution), summed over layers and
    averaged over positions. The model itself is frozen; only translators learn.
    """
    ad = adapt(model)
    torch.manual_seed(seed)
    batches = [ad.encode(t) for t in texts if t]
    if not batches:
        raise ValueError("fit_tuned_lens needs at least one non-empty text")
    caches = [ad.run(b) for b in batches]  # model is frozen: cache once
    n_points = len(caches[0].resid()) - 1  # translators for embed + all but last
    lens = TunedLens(n_points, ad.d_model).to(ad.device)
    opt = torch.optim.Adam(lens.parameters(), lr=lr)
    curve: list[float] = []
    for step in range(steps):
        cache = caches[step % len(caches)]
        resids = cache.resid()
        with torch.no_grad():
            target = torch.log_softmax(ad.unembed(resids[-1]).float(), dim=-1)
        loss = torch.zeros((), device=ad.device)
        for layer in range(n_points):
            pred = torch.log_softmax(
                ad.unembed(lens(layer, resids[layer])).float(), dim=-1
            )
            loss = loss + torch.sum(target.exp() * (target - pred), dim=-1).mean()
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        curve.append(float(loss.detach()))
    for p in ad.model.parameters():  # the unembed saw grads; make sure none leak
        p.grad = None
    return lens, curve

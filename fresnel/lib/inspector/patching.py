"""View 3 -- activation patching: which activations *cause* the answer.

Lens and attention views show correlations. Patching tests causation:

1. Run a **clean** prompt (model answers A) and a **corrupt** one of the same
   length (model answers B). Record the clean activations.
2. Re-run the corrupt prompt, but overwrite one activation -- one layer, one
   position -- with its clean value.
3. Measure how far the answer moves back toward A.

The metric is the logit difference `logit(A) - logit(B)` at the last position,
normalised so 0 = "as corrupt" and 1 = "fully restored to clean". A cell near 1
means that activation alone carries the information that decides the answer.
That is what tells you *where to edit* in weight-space programming.

Sites: `resid_pre`, `attn_out`, `mlp_out` give [layer][position] grids; `z`
gives a [layer][head] grid (each head patched at every position at once).
Cost: one forward per cell -- fine for small models, which is the point here.
"""

from __future__ import annotations

from typing import Any

import torch

from fresnel.lib.inspector.model import adapt

GRID_SITES = ("resid_pre", "attn_out", "mlp_out")


def activation_patching(
    model: Any,
    clean: str,
    corrupt: str,
    answer: str | None = None,
    wrong: str | None = None,
    sites: tuple[str, ...] = ("resid_pre", "attn_out", "mlp_out", "z"),
) -> dict[str, Any]:
    ad = adapt(model)
    clean_ids = ad.encode(clean)
    corrupt_ids = ad.encode(corrupt)
    if clean_ids.shape != corrupt_ids.shape:
        raise ValueError(
            f"clean and corrupt must tokenize to the same length "
            f"({clean_ids.size(1)} vs {corrupt_ids.size(1)})"
        )
    clean_cache = ad.run(clean_ids)
    corrupt_cache = ad.run(corrupt_ids)
    assert clean_cache.logits is not None and corrupt_cache.logits is not None

    def pick(tok: str | None, logits: torch.Tensor) -> int:
        if tok:
            return int(ad.encode(tok)[0, 0])
        return int(logits[0, -1].argmax())

    a = pick(answer, clean_cache.logits)
    b = pick(wrong, corrupt_cache.logits)
    if a == b:  # both prompts predict the same thing; contrast with the runner-up
        b = int(corrupt_cache.logits[0, -1].topk(2).indices[1])

    def metric(logits: torch.Tensor) -> float:
        return float(logits[0, -1, a] - logits[0, -1, b])

    m_clean = metric(clean_cache.logits)
    m_corrupt = metric(corrupt_cache.logits)
    denom = m_clean - m_corrupt if abs(m_clean - m_corrupt) > 1e-6 else 1e-6

    def patched(site: str, layer: int, pos: int | None, head: int | None) -> float:
        src = clean_cache[(site, layer)]

        def hook(s: str, lyr: int, t: torch.Tensor) -> torch.Tensor | None:
            if s != site or lyr != layer:
                return None
            t = t.clone()
            if head is not None:
                t[:, :, head] = src[:, :, head]
            else:
                t[:, pos] = src[:, pos]
            return t

        cache = ad.run(corrupt_ids, hook)
        assert cache.logits is not None
        return round((metric(cache.logits) - m_corrupt) / denom, 4)

    t = clean_ids.size(1)
    results: dict[str, list[list[float]]] = {}
    for site in sites:
        if site in GRID_SITES:
            results[site] = [
                [patched(site, layer, p, None) for p in range(t)]
                for layer in range(ad.n_layers)
            ]
        elif site == "z":
            results[site] = [
                [patched("z", layer, None, h) for h in range(ad.n_heads)]
                for layer in range(ad.n_layers)
            ]
        else:
            raise ValueError(f"unknown site {site!r}")
    return {
        "clean_tokens": [ad.token_str(int(i)) for i in clean_ids[0]],
        "corrupt_tokens": [ad.token_str(int(i)) for i in corrupt_ids[0]],
        "answer": ad.token_str(a),
        "wrong": ad.token_str(b),
        "metric_clean": round(m_clean, 4),
        "metric_corrupt": round(m_corrupt, 4),
        "results": results,  # site -> [layer][position] (or [layer][head] for z)
    }

"""View 2 -- attention patterns, with known head types labelled automatically.

Patterns alone are hard to read at scale. Most well-studied heads fall into a
few types, each with a cheap numeric test:

- **previous-token**: attends from position i to i-1. Score = mean p(i -> i-1).
- **first-token / sink**: parks attention on position 0 when it has nothing to
  do. Score = mean p(i -> 0) over i > 0.
- **induction** (Olsson et al., 2022): on a sequence repeated twice, a token in
  the second copy attends to the token *after* its earlier occurrence -- the
  mechanism behind in-context copying. Score = mean p(i -> i - n + 1) over the
  second copy, measured on a random repeated sequence, not the user's text.

A head gets a label when its score passes `threshold`. Scores are always
returned, so the UI can show "how induction-y" every head is, not just a tag.
"""

from __future__ import annotations

from typing import Any

import torch

from fresnel.lib.inspector.model import adapt


def head_scores(
    model: Any, text: str, repeat_len: int = 10, seed: int = 0
) -> dict[str, list[list[float]]]:
    """Per-head [layer][head] scores for previous-token, first-token, induction."""
    ad = adapt(model)
    tokens = ad.encode(text)
    cache = ad.run(tokens)
    prev: list[list[float]] = []
    first: list[list[float]] = []
    for layer in range(ad.n_layers):
        pat = cache[("pattern", layer)][0]  # [H, T, T]
        t = pat.size(-1)
        if t > 1:
            idx = torch.arange(1, t)
            prev.append(
                [
                    round(float(pat[h, idx, idx - 1].mean()), 4)
                    for h in range(ad.n_heads)
                ]
            )
            first.append(
                [round(float(pat[h, 1:, 0].mean()), 4) for h in range(ad.n_heads)]
            )
        else:
            prev.append([0.0] * ad.n_heads)
            first.append([0.0] * ad.n_heads)

    # Induction: random tokens repeated twice, scored on the second copy.
    gen = torch.Generator().manual_seed(seed)
    vocab = len(ad.vocab or []) or 2
    block = getattr(ad.model, "block_size", 2 * repeat_len + 1)
    n = max(2, min(repeat_len, (block - 1) // 2))
    rand = torch.randint(0, vocab, (1, n), generator=gen).to(ad.device)
    rep = torch.cat([rand, rand], dim=1)
    rcache = ad.run(rep)
    induction: list[list[float]] = []
    q = torch.arange(n + 1, 2 * n)
    for layer in range(ad.n_layers):
        pat = rcache[("pattern", layer)][0]
        induction.append(
            [round(float(pat[h, q, q - n + 1].mean()), 4) for h in range(ad.n_heads)]
        )
    return {"previous_token": prev, "first_token": first, "induction": induction}


def attention(model: Any, text: str, threshold: float = 0.4) -> dict[str, Any]:
    """Every head's pattern on `text`, plus scores and labels per head."""
    ad = adapt(model)
    tokens = ad.encode(text)
    cache = ad.run(tokens)
    patterns = [
        [
            [
                [round(float(v), 4) for v in row]
                for row in cache[("pattern", layer)][0, h]
            ]
            for h in range(ad.n_heads)
        ]
        for layer in range(ad.n_layers)
    ]
    scores = head_scores(model, text)
    labels: list[list[str | None]] = []
    for layer in range(ad.n_layers):
        row: list[str | None] = []
        for h in range(ad.n_heads):
            best = max(scores, key=lambda k: scores[k][layer][h])
            row.append(best if scores[best][layer][h] >= threshold else None)
        labels.append(row)
    return {
        "tokens": [ad.token_str(int(i)) for i in tokens[0]],
        "n_layers": ad.n_layers,
        "n_heads": ad.n_heads,
        "patterns": patterns,  # [layer][head][query][key]
        "scores": scores,
        "labels": labels,
    }

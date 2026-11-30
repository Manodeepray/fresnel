"""View 5 -- weight view: matrices as objects, and how they changed.

No forward passes here; this reads the weights directly.

Per matrix:
- **Frobenius / spectral norm** -- overall size and largest stretch.
- **Stable rank** = ||W||_F^2 / ||W||_2^2 -- how many directions carry energy.
- **Singular values** -- the spectrum, for the spectrum plot.
- **Heavy-tail alpha** -- fit a power law to the tail of the eigenvalues of
  W^T W (Hill estimator). Martin & Mahoney's "heavy-tailed self-regularization":
  well-trained layers tend toward alpha in ~[2, 6]; alpha > 6 often means
  under-trained, < 2 over-fit. A heuristic, not a law -- shown as one.

Between two checkpoints (`weight_diff`): per matrix ||dW||_F, relative change
||dW||/||W||, and the **rank-1 energy** sigma_1^2 / sum sigma^2 of dW. A dW that
is nearly rank 1 is one direction being written in -- exactly the signature a
weight-space edit (or a narrow fine-tune) leaves. This is where the old
spectral / Delta-W / intruder-dimension research idea plugs into the platform.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from fresnel.lib.inspector.model import adapt


def hill_alpha(eigs: torch.Tensor, tail_frac: float = 0.5) -> float | None:
    """Hill estimator of the power-law exponent of the largest `tail_frac` eigenvalues."""
    e = torch.sort(eigs[eigs > 1e-12], descending=True).values
    k = max(2, int(len(e) * tail_frac))
    if len(e) < 3:
        return None
    tail = e[:k]
    logs = torch.log(tail / tail[-1])
    denom = float(logs[:-1].sum())
    if denom <= 0:
        return None
    return round(1.0 + (k - 1) / denom, 3)


def _svals(w: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(w.float())  # type: ignore[no-any-return]


def weight_stats(model: Any, max_svals: int = 64) -> dict[str, Any]:
    ad = adapt(model)
    rows = []
    seen: set[int] = set()
    for name, layer, w in ad.named_matrices():
        if id(w) in seen:  # tied embeddings appear twice
            continue
        seen.add(id(w))
        s = _svals(w)
        fro = float(torch.linalg.norm(w.float()))
        spec = float(s[0])
        rows.append(
            {
                "name": name,
                "layer": layer,
                "shape": list(w.shape),
                "fro": round(fro, 4),
                "spectral": round(spec, 4),
                "stable_rank": round(fro**2 / max(spec**2, 1e-12), 3),
                "alpha": hill_alpha(s**2),
                "svals": [round(float(v), 4) for v in s[:max_svals]],
            }
        )
    return {"n_layers": ad.n_layers, "matrices": rows}


def weight_diff(model_a: Any, model_b: Any, max_svals: int = 16) -> dict[str, Any]:
    """How `model_b` differs from `model_a`, matrix by matrix (same architecture)."""
    a, b = adapt(model_a), adapt(model_b)
    mats_b = {name: w for name, _, w in b.named_matrices()}
    rows = []
    for name, layer, wa in a.named_matrices():
        wb = mats_b.get(name)
        if wb is None or wb.shape != wa.shape:
            continue
        dw = (wb.float() - wa.float()).to(wa.device)
        s = _svals(dw)
        energy = float((s**2).sum())
        fro = math.sqrt(energy)
        rows.append(
            {
                "name": name,
                "layer": layer,
                "dw_fro": round(fro, 6),
                "relative": round(
                    fro / max(float(torch.linalg.norm(wa.float())), 1e-12), 6
                ),
                "rank1_energy": round(float(s[0] ** 2) / energy, 4)
                if energy > 0
                else None,
                "dw_svals": [round(float(v), 6) for v in s[:max_svals]],
                "frac_changed": round(float((dw.abs() > 1e-8).float().mean()), 6),
            }
        )
    return {"matrices": rows}

"""View 4 -- direction finder: from "two groups of prompts" to "these weights".

This is the bridge from inspecting to editing (weight-space programming).

1. **Find**: give two prompt sets that differ in one concept (e.g. answers that
   carry a digit vs. answers that don't). At each layer, take the residual stream
   at a position and compute the **difference of means** between the sets. That
   vector is a candidate "concept direction". Its quality is measured by how well
   projecting onto it separates the two sets (best-threshold accuracy) -- per
   layer, so you see where the concept becomes linearly readable.

2. **Locate**: the residual stream is a sum of what each component writes. Every
   column of an attention out-projection or MLP down-projection is a direction
   some component can write. Cosine similarity between the concept direction and
   every such column says which layers and neurons write it -- the edit targets.

3. **Export**: the direction plus its top columns, as JSON, for the
   Weight-space tab (Phase 9) to project out or amplify.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from fresnel.lib.inspector.model import NanoGPTAdapter, adapt


def _stack(ad: NanoGPTAdapter, texts: list[str], position: int) -> list[torch.Tensor]:
    """Residual stream at `position` for each text: list over layers of [N, d]."""
    per_text = [ad.run(ad.encode(t)).resid() for t in texts]
    n_points = len(per_text[0])
    return [
        torch.stack([r[layer][0, position] for r in per_text])
        for layer in range(n_points)
    ]


def _best_threshold_accuracy(pos: torch.Tensor, neg: torch.Tensor) -> float:
    scores = torch.cat([pos, neg])
    labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
    best = 0.0
    for thr in scores:
        acc = float(((scores >= thr).float() == labels).float().mean())
        best = max(best, acc, 1 - acc)
    return best


def find_direction(
    model: Any,
    positive: list[str],
    negative: list[str],
    layer: int | None = None,
    position: int = -1,
) -> dict[str, Any]:
    """Difference-of-means direction at every layer; returns the chosen layer's.

    `layer=None` picks the layer where the two sets separate best.
    """
    if len(positive) < 2 or len(negative) < 2:
        raise ValueError("need at least two prompts in each set")
    ad = adapt(model)
    pos = _stack(ad, positive, position)
    neg = _stack(ad, negative, position)
    per_layer = []
    dirs = []
    for i, (p, n) in enumerate(zip(pos, neg, strict=True)):
        d = p.mean(0) - n.mean(0)
        unit = d / (d.norm() + 1e-8)
        dirs.append(unit)
        pp, nn_ = p @ unit, n @ unit
        spread = torch.cat([pp, nn_]).std() + 1e-8
        per_layer.append(
            {
                "layer": i,
                "label": "embed" if i == 0 else f"after L{i - 1}",
                "accuracy": round(_best_threshold_accuracy(pp, nn_), 4),
                "separation": round(float((pp.mean() - nn_.mean()) / spread), 4),
                "norm": round(float(d.norm()), 4),
            }
        )
    best = max(
        range(len(per_layer)),
        key=lambda i: (per_layer[i]["accuracy"], per_layer[i]["separation"]),
    )
    chosen: int = layer if layer is not None else best
    unit = dirs[chosen]
    return {
        "layer": chosen,
        "position": position,
        "per_layer": per_layer,
        "direction": [round(float(v), 6) for v in unit],
        "projections": {
            "positive": [round(float(v), 4) for v in pos[chosen] @ unit],
            "negative": [round(float(v), 4) for v in neg[chosen] @ unit],
        },
        "locate": locate_direction(model, unit),
    }


def locate_direction(
    model: Any, direction: torch.Tensor | list[float], top: int = 8
) -> dict[str, Any]:
    """Which weight columns write `direction` into the residual stream."""
    ad = adapt(model)
    d = torch.as_tensor(direction, dtype=torch.float, device=ad.device)
    d = d / (d.norm() + 1e-8)
    layers = []
    top_cols: list[dict[str, Any]] = []
    for layer in range(ad.n_layers):
        row: dict[str, Any] = {"layer": layer}
        for kind, w in ad.write_matrices(layer).items():
            cols = w.detach().float()  # [d_model, n_cols]
            cos = (d @ cols) / (cols.norm(dim=0) + 1e-8)
            row[kind] = {
                "max_abs_cos": round(float(cos.abs().max()), 4),
                "n_above_0.5": int((cos.abs() > 0.5).sum()),
                "cos": [round(float(c), 3) for c in cos],
            }
            vals, idx = cos.abs().topk(min(top, cos.numel()))
            top_cols += [
                {
                    "layer": layer,
                    "matrix": kind,
                    "column": int(i),
                    "cos": round(float(cos[i]), 4),
                }
                for i in idx
                if float(vals[0]) > 0
            ]
        layers.append(row)
    top_cols.sort(key=lambda c: -abs(c["cos"]))
    return {"layers": layers, "top_columns": top_cols[:top]}


def export_direction(result: dict[str, Any], name: str, out_dir: str | Path) -> Path:
    """Save a `find_direction` result for the Weight-space tab. Returns the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    payload = {k: result[k] for k in ("layer", "position", "direction")}
    payload["name"] = name
    payload["top_columns"] = result["locate"]["top_columns"]
    path.write_text(json.dumps(payload, indent=2))
    return path

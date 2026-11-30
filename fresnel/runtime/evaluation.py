"""Evaluate a saved checkpoint against the data its run trained on.

The run's `graph.json` says which data node fed it. We rebuild **only that
node's dataset**, by calling the node's declared `target` with its saved params
(the same call the compiled script made), then run `fresnel.lib.evaluate`.
This is not a graph interpreter: one factory call, no wiring, no training.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from fresnel.errors import FresnelError
from fresnel.registry import get_node, load_builtin_nodes
from fresnel.runtime.checkpoints import checkpoint_path


def _dataset_for(run_dir: Path) -> Any:
    try:
        graph = json.loads((run_dir / "graph.json").read_text())
    except (OSError, ValueError) as exc:
        raise FresnelError(f"run {run_dir.name} has no readable graph.json") from exc
    load_builtin_nodes()
    for node in graph.get("nodes", []):
        if not node["type"].startswith("data."):
            continue
        cls = get_node(node["type"])
        params = {k: s.default for k, s in cls.params.items() if s.default is not None}
        params.update(node.get("params") or {})
        params["device"] = "cpu"
        module, _, fn = cls.target.rpartition(".")
        return getattr(importlib.import_module(module), fn)(**params)
    raise FresnelError(f"run {run_dir.name} has no data node to evaluate against")


def evaluate_checkpoint(
    ref: str, n: int = 64, device: str = "cpu", home: Path | str | None = None
) -> dict[str, Any]:
    """`{"checkpoint", "val_loss", "val_accuracy", "train_accuracy", "samples"}`.

    Accuracies are None for datasets without prompts (plain text corpora).
    """
    from fresnel.lib.evaluate import evaluate
    from fresnel.lib.models import from_checkpoint

    path = checkpoint_path(ref, home)
    model = from_checkpoint(str(path), device=device)
    dataset = _dataset_for(path.parent.parent)
    return {"checkpoint": ref, **evaluate(model, dataset, n=n)}

"""Evaluate a trained model on its task: held-out accuracy, val loss, samples."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from fresnel.lib.objectives import _encode_batch, sample, task_accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module, dataset: Any, n: int = 64, batches: int = 4
) -> dict[str, Any]:
    """Greedy accuracy (val + train, task datasets only), mean val loss, samples."""
    model.eval()
    device = next(model.parameters()).device
    losses = []
    for _ in range(batches):
        x, y = dataset.batch(16, split="val")
        _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss))
    out: dict[str, Any] = {
        "val_loss": sum(losses) / len(losses),
        "val_accuracy": task_accuracy(model, dataset, n=n, split="val"),
        "train_accuracy": task_accuracy(model, dataset, n=n, split="train"),
        "samples": [],
    }
    if hasattr(dataset, "prompts"):
        pairs = dataset.prompts(8, split="val")
        ids = _encode_batch(dataset, [p for p, _ in pairs], str(device))
        gen = sample(model, ids, dataset.max_answer_len, temperature=0)
        for row, (p, ans) in zip(gen.tolist(), pairs, strict=True):
            got = dataset.decode(row).split("\n", 1)[0]
            out["samples"].append(
                {"prompt": p, "expected": ans, "got": got, "ok": got == ans}
            )
    return out

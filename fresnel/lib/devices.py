"""Devices: what this machine has, and what a node's `device` param means.

Every node that holds tensors takes a `device` param (`ParamSpec("device")`):

    "cpu" | "cuda" | "cuda:N" | "mps" | "auto" | "inherit"

- `auto`    -- best available: cuda, then mps, then cpu.
- `inherit` -- follow what you are connected to. A **trainer** set to inherit
  trains wherever its model already is, so selecting `cuda:1` on the model node
  is enough. A **dataset** set to inherit keeps its data on the CPU and the
  trainer moves each batch to its own device (the usual, memory-cheap choice).
  For a model there is nothing upstream to follow, so inherit means cpu.

`list_devices` is what `GET /api/system/devices` returns, so the UI offers the
server's real GPUs -- the machine that trains, which on a remote box is not the
one running the browser.
"""

from __future__ import annotations

from typing import Any

import torch


def resolve_device(device: str = "cpu", like: Any = None) -> str:
    """Turn `auto` / `inherit` into a concrete device string.

    `like` is what `inherit` follows: a module (its parameters' device), a
    tensor, or a device. Without it, `inherit` means cpu.
    """
    if device == "inherit":
        if like is None:
            return "cpu"
        if isinstance(like, torch.nn.Module):
            p = next(like.parameters(), None)
            return str(p.device) if p is not None else "cpu"
        if isinstance(like, torch.Tensor):
            return str(like.device)
        return str(like)
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def list_devices() -> list[dict[str, Any]]:
    """Every device torch can use here, CPU first. JSON-ready."""
    out: list[dict[str, Any]] = [{"id": "cpu", "label": "CPU", "kind": "cpu"}]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            entry: dict[str, Any] = {
                "id": f"cuda:{i}",
                "label": props.name,
                "kind": "cuda",
                "memory_gb": round(props.total_memory / 1e9, 1),
            }
            try:
                free, _ = torch.cuda.mem_get_info(i)
                entry["free_gb"] = round(free / 1e9, 1)
            except RuntimeError:
                pass
            out.append(entry)
    if torch.backends.mps.is_available():
        out.append({"id": "mps", "label": "Apple GPU (MPS)", "kind": "mps"})
    return out


def memory_gb(device: str) -> float | None:
    """Peak memory allocated on a CUDA device so far, in GB; None elsewhere."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated(torch.device(device)) / 1e9, 3)


__all__ = ["list_devices", "memory_gb", "resolve_device"]

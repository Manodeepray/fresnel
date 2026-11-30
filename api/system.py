"""`/system`: facts about the machine the server (and every run) is on.

On a remote GPU box this is the box, not the laptop running the browser --
which is exactly what a device picker needs to list.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/devices")
def devices() -> dict[str, Any]:
    """`{"devices": [...], "torch": version | None}`. CPU only without torch."""
    try:
        import torch

        from fresnel.models import list_devices
    except ImportError:
        return {
            "devices": [{"id": "cpu", "label": "CPU", "kind": "cpu"}],
            "torch": None,
        }
    return {"devices": list_devices(), "torch": torch.__version__}

"""Inspector endpoints: views 1-5 over a saved checkpoint, no training involved.

Thin by design (CLAUDE.md §7): each endpoint parses a request, loads the model
through a small cache, and calls one `fresnel.inspector` function. torch is
imported lazily so the rest of the API starts without it.

Checkpoints are addressed only as `run:<run_id>[/<tag>]`, never as raw paths,
so a request cannot point the server at an arbitrary file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from fresnel.runtime import checkpoints
from fresnel.runtime.control import home_dir

router = APIRouter(prefix="/inspector", tags=["inspector"])

_lenses: dict[tuple[str, float], Any] = {}  # (path, mtime) -> TunedLens


def _path(ref: str) -> Path:
    try:
        return checkpoints.checkpoint_path(ref)
    except checkpoints.CheckpointError as exc:
        code = 400 if "must look like" in str(exc) else 404
        raise HTTPException(code, str(exc)) from exc


def _adapter(ref: str, device: str = "cpu") -> Any:
    _path(ref)  # turn a bad ref into a 400/404 first
    return checkpoints.load_model(ref, device)


def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class Base(BaseModel):
    checkpoint: str
    device: str = Field("cpu", pattern=r"^(auto|cpu|mps|cuda(:\d+)?)$")


class LensReq(Base):
    text: str
    top_k: int = 5
    kind: str = "logit"  # "logit" | "tuned"
    fit_texts: list[str] = Field(default_factory=list)
    fit_steps: int = 200


class AttnReq(Base):
    text: str
    threshold: float = 0.4


class PatchReq(Base):
    clean: str
    corrupt: str
    answer: str | None = None
    wrong: str | None = None


class DirReq(Base):
    positive: list[str]
    negative: list[str]
    layer: int | None = None
    position: int = -1
    export_name: str | None = None


class WeightReq(Base):
    compare: str | None = None  # second checkpoint for dW


@router.get("/checkpoints")
def list_checkpoints() -> list[dict[str, Any]]:
    """Every checkpoint under the FRESNEL home, newest first."""
    return checkpoints.list_checkpoints()


@router.post("/lens")
def lens(req: LensReq) -> dict[str, Any]:
    import fresnel.inspector as insp

    ad = _adapter(req.checkpoint, req.device)
    if req.kind == "logit":
        return _call(insp.logit_lens, ad.model, req.text, top_k=req.top_k)  # type: ignore[no-any-return]
    if req.kind != "tuned":
        raise HTTPException(422, f"unknown lens kind {req.kind!r}")
    path = _path(req.checkpoint)
    key = (str(path), path.stat().st_mtime)
    curve: list[float] = []
    if key not in _lenses:
        texts = req.fit_texts or [req.text]
        _lenses[key], curve = _call(
            insp.fit_tuned_lens, ad.model, texts, steps=req.fit_steps
        )
    out = _call(insp.tuned_lens, ad.model, req.text, _lenses[key], top_k=req.top_k)
    out["fit_curve"] = curve
    return out  # type: ignore[no-any-return]


@router.post("/attention")
def attention(req: AttnReq) -> dict[str, Any]:
    import fresnel.inspector as insp

    return _call(
        insp.attention,
        _adapter(req.checkpoint, req.device).model,
        req.text,
        req.threshold,
    )  # type: ignore[no-any-return]


@router.post("/patching")
def patching(req: PatchReq) -> dict[str, Any]:
    import fresnel.inspector as insp

    model = _adapter(req.checkpoint, req.device).model
    return _call(
        insp.activation_patching, model, req.clean, req.corrupt, req.answer, req.wrong
    )  # type: ignore[no-any-return]


@router.post("/direction")
def direction(req: DirReq) -> dict[str, Any]:
    import fresnel.inspector as insp

    model = _adapter(req.checkpoint, req.device).model
    out = _call(
        insp.find_direction, model, req.positive, req.negative, req.layer, req.position
    )
    if req.export_name:
        if not re.match(r"^[A-Za-z0-9_\-]+$", req.export_name):
            raise HTTPException(400, "export name: letters, digits, _ and - only")
        out["exported"] = str(
            insp.export_direction(
                out, req.export_name, home_dir() / "inspector" / "directions"
            )
        )
    return out  # type: ignore[no-any-return]


@router.post("/weights")
def weights(req: WeightReq) -> dict[str, Any]:
    import fresnel.inspector as insp

    model = _adapter(req.checkpoint, req.device).model
    out: dict[str, Any] = _call(insp.weight_stats, model)
    if req.compare:
        out["diff"] = _call(
            insp.weight_diff, _adapter(req.compare, req.device).model, model
        )
        out["compare"] = req.compare
    return out

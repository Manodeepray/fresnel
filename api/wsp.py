"""Weight-space endpoints: run edit programs, read, compare, accept, discard.

Thin shell over `fresnel.runtime.wsp`. The Weight-space tab and the agent's
`run_weight_edit` tool use the same `run_program`. Running a program executes
its Python on this machine (out of process, budgeted): same trust model as
plugins, so keep `fresnel serve --token` on shared networks.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fresnel.errors import FresnelError
from fresnel.runtime import wsp

router = APIRouter(prefix="/wsp", tags=["weight-space"])


class ProgramPayload(BaseModel):
    base: str
    code: str
    goal: str = ""
    budget: int = wsp.DEFAULT_BUDGET
    timeout: int = wsp.DEFAULT_TIMEOUT
    n_eval: int = 200
    device: str = "cpu"
    parent: str | None = None


class TextPayload(BaseModel):
    text: str
    device: str = "cpu"


class StatePayload(BaseModel):
    state: str


def _fail(exc: FresnelError) -> HTTPException:
    return HTTPException(404 if str(exc).startswith("no edit") else 422, str(exc))


@router.get("/template")
def template(goal: str = "remove a failure mode", layer: int = 1) -> dict[str, str]:
    return {"code": wsp.template(goal, layer)}


@router.get("/edits")
def list_edits() -> list[dict[str, Any]]:
    return wsp.list_edits()


@router.post("/edits")
def run_edit(body: ProgramPayload) -> dict[str, Any]:
    """Blocks until the program finishes (or times out): CPU edits are seconds."""
    try:
        return wsp.run_program(
            body.base,
            body.code,
            goal=body.goal,
            budget=body.budget,
            timeout=body.timeout,
            n_eval=body.n_eval,
            device=body.device,
            author="user",
            parent=body.parent,
        )
    except FresnelError as exc:
        raise _fail(exc) from exc


@router.get("/edits/{edit_id}")
def read_edit(edit_id: str) -> dict[str, Any]:
    try:
        return wsp.read_edit(edit_id)
    except FresnelError as exc:
        raise _fail(exc) from exc


@router.post("/edits/{edit_id}/compare")
def compare(edit_id: str, body: TextPayload) -> dict[str, Any]:
    try:
        return wsp.compare(edit_id, body.text, body.device)
    except (FresnelError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.patch("/edits/{edit_id}")
def set_state(edit_id: str, body: StatePayload) -> dict[str, Any]:
    try:
        return wsp.set_state(edit_id, body.state)
    except FresnelError as exc:
        raise _fail(exc) from exc


@router.delete("/edits/{edit_id}")
def discard(edit_id: str) -> dict[str, Any]:
    try:
        return wsp.discard(edit_id)
    except FresnelError as exc:
        raise _fail(exc) from exc

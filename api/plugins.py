"""Plugin endpoints: the human side of the agent's `write_node` tool.

Thin shell over `fresnel.runtime.plugins`. A node written in the Canvas's
"new node" editor goes through the same `install` as one the agent writes:
checked out of process, its test run, and only then loaded. So people and
agents share one surface (ROADMAP Phase 7 rule).

Installing runs the submitted Python on this machine, exactly like the agent's
approved `write_node`. Behind `fresnel serve --token` that is fine (only token
holders reach it); never expose the API without a token on a shared network.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fresnel.errors import FresnelError
from fresnel.runtime import plugins

router = APIRouter(prefix="/plugins", tags=["plugins"])


class PluginPayload(BaseModel):
    name: str
    code: str
    test_code: str = ""


def _fail(exc: FresnelError) -> HTTPException:
    missing = str(exc).startswith("no plugin")
    return HTTPException(404 if missing else 422, str(exc))


@router.get("")
def list_plugins() -> list[dict[str, Any]]:
    """Installed plugins: nodes, inspect functions, author (agent/user), errors."""
    return plugins.list_plugins()


@router.get("/template")
def plugin_template(name: str = "my_node") -> dict[str, str]:
    """A working starter plugin + test to edit."""
    try:
        return plugins.template(name)
    except FresnelError as exc:
        raise _fail(exc) from exc


@router.get("/{name}")
def read_plugin(name: str) -> dict[str, Any]:
    """One plugin's source and test."""
    try:
        return plugins.read_plugin(name)
    except FresnelError as exc:
        raise _fail(exc) from exc


@router.post("")
def install_plugin(body: PluginPayload) -> dict[str, Any]:
    """Check, test and install (or replace) a plugin written by a person."""
    try:
        return plugins.install(body.name, body.code, body.test_code, author="user")
    except FresnelError as exc:
        raise _fail(exc) from exc


@router.delete("/{name}")
def delete_plugin(name: str) -> dict[str, Any]:
    """Remove a plugin; its nodes leave the palette at once."""
    try:
        return plugins.remove(name)
    except FresnelError as exc:
        raise _fail(exc) from exc

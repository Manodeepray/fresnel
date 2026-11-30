"""Agent endpoints: sessions, messages, approvals, and a WebSocket timeline.

Thin shell over `fresnel.agent`. A message or an approval starts the loop on a
background thread and returns at once; the UI follows the session over
`/ws/agent/{id}`, which polls the session file the same way `/ws/runs/{id}`
polls run status (no broker).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from fresnel.agent import (
    AUTONOMY,
    Agent,
    SessionStore,
    describe_config,
    list_models,
)
from fresnel.agent.profiles import PROFILES
from fresnel.agent.providers import Provider, ProviderError
from fresnel.agent.skills import all_skills
from fresnel.agent.tools import TOOLS
from fresnel.errors import FresnelError

router = APIRouter(tags=["agent"])

STREAM_INTERVAL = 0.4
_active: set[str] = set()
"""Sessions with a loop thread running in this process."""
_active_lock = threading.Lock()


def _store() -> SessionStore:
    return SessionStore()


def _agent(request: Request) -> Agent:
    """One Agent per process. Each session builds its own provider from `.env`
    (a missing key fails that session with an error event, not server start).
    Tests pin one provider with `app.state.agent_provider`."""
    state = request.app.state
    fixed: Provider | None = getattr(state, "agent_provider", None)
    agent: Agent | None = getattr(state, "agent", None)
    if agent is None or agent.provider is not fixed:
        agent = Agent(fixed)
        state.agent = agent
    return agent


def _require_provider(request: Request) -> None:
    if getattr(request.app.state, "agent_provider", None) is None:
        config = describe_config()
        if not config["configured"]:
            raise HTTPException(503, config["error"])


def _start(session_id: str, work: Any) -> None:
    with _active_lock:
        if session_id in _active:
            raise HTTPException(409, "the agent is still working on this session")
        _active.add(session_id)

    def run() -> None:
        try:
            work()
        except FresnelError:
            pass  # recorded on the session by the loop, or a race we can drop
        finally:
            with _active_lock:
                _active.discard(session_id)

    threading.Thread(target=run, name=f"agent-{session_id}", daemon=True).start()


def _get(session_id: str) -> dict[str, Any]:
    try:
        return _store().get(session_id).to_dict()
    except FresnelError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/agent/config")
def agent_config() -> dict[str, Any]:
    """Provider and model from `.env`, or why it isn't configured. Never the key."""
    return describe_config() | {
        "autonomy": list(AUTONOMY),
        "profiles": [
            {
                "name": p.name,
                "description": p.description,
                "tools": [t.name for t in p.allowed()],
            }
            for p in PROFILES.values()
        ],
        "skills": [
            {"name": k.name, "description": k.description, "source": k.source}
            for k in all_skills().values()
        ],
        "tools": [
            {"name": t.name, "risk": t.risk, "description": t.description}
            for t in TOOLS.values()
        ],
    }


@router.get("/agent/models")
def agent_models(provider: str = "") -> list[dict[str, Any]]:
    """Models a configured provider offers, for the model picker. One call to
    the provider's `/models` (OpenRouter: tool-capable only); Azure lists the
    deployments named in `.env`, since listing them needs management creds."""
    try:
        return list_models(provider or None)
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.get("/agent/sessions")
def list_sessions() -> list[dict[str, Any]]:
    return _store().list()


class NewSession(BaseModel):
    autonomy: str = "ask"
    provider: str = ""
    model: str = ""
    profile: str = "general"


@router.post("/agent/sessions")
def create_session(body: NewSession) -> dict[str, Any]:
    if body.autonomy not in AUTONOMY:
        raise HTTPException(422, f"autonomy must be one of {AUTONOMY}")
    if body.profile not in PROFILES:
        raise HTTPException(422, f"profile must be one of {sorted(PROFILES)}")
    return (
        _store()
        .create(  # type: ignore[arg-type]
            body.autonomy, body.provider, body.model, body.profile
        )
        .to_dict()
    )


@router.get("/agent/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    return _get(session_id) | {"busy": session_id in _active}


@router.delete("/agent/sessions/{session_id}", status_code=204)
def delete_session(session_id: str) -> None:
    if session_id in _active:
        raise HTTPException(409, "the agent is still working on this session")
    _store().delete(session_id)


class SessionPatch(BaseModel):
    autonomy: str | None = None
    provider: str | None = None
    model: str | None = None


@router.patch("/agent/sessions/{session_id}")
def patch_session(
    session_id: str, body: SessionPatch, request: Request
) -> dict[str, Any]:
    """Change autonomy, provider or model. Takes effect on the next turn."""
    _get(session_id)
    try:
        return (
            _agent(request)
            .configure(
                session_id,
                autonomy=body.autonomy,  # type: ignore[arg-type]
                provider=body.provider,
                model=body.model,
            )
            .summary()
        )
    except FresnelError as exc:
        raise HTTPException(422, str(exc)) from exc


class Message(BaseModel):
    text: str
    context: dict[str, Any] = {}


@router.post("/agent/sessions/{session_id}/messages", status_code=202)
def send_message(session_id: str, body: Message, request: Request) -> dict[str, Any]:
    session = _get(session_id)
    if session["status"] == "waiting":
        raise HTTPException(409, "approve or reject the pending call first")
    if not body.text.strip():
        raise HTTPException(422, "empty message")
    _require_provider(request)
    agent = _agent(request)
    _start(session_id, lambda: agent.send(session_id, body.text, body.context))
    return {"status": "accepted"}


class Approval(BaseModel):
    approve: bool
    note: str = ""


@router.post("/agent/sessions/{session_id}/approval", status_code=202)
def approve(session_id: str, body: Approval, request: Request) -> dict[str, Any]:
    session = _get(session_id)
    if session["status"] != "waiting":
        raise HTTPException(409, "nothing is waiting for approval")
    agent = _agent(request)
    _start(session_id, lambda: agent.resolve(session_id, body.approve, body.note))
    return {"status": "accepted"}


@router.websocket("/ws/agent/{session_id}")
async def stream_session(socket: WebSocket, session_id: str, after: int = 0) -> None:
    """Events past `after`, then deltas, plus status on every change."""
    await socket.accept()
    store = _store()
    seen = after
    last_status: tuple[str, bool] | None = None
    try:
        while True:
            try:
                session = store.get(session_id)
            except FresnelError:
                await socket.send_json(
                    {"type": "error", "text": f"no session {session_id}"}
                )
                return
            except ValueError:
                await asyncio.sleep(STREAM_INTERVAL)  # caught a write mid-replace
                continue
            fresh = [e for e in session.to_dict()["events"] if e["seq"] > seen]
            status = (session.status, session_id in _active)
            if fresh or status != last_status:
                await socket.send_json(
                    {
                        "type": "tick",
                        "status": session.status,
                        "busy": status[1],
                        "autonomy": session.autonomy,
                        "events": fresh,
                    }
                )
                if fresh:
                    seen = fresh[-1]["seq"]
                last_status = status
            await asyncio.sleep(STREAM_INTERVAL)
    except WebSocketDisconnect:
        return

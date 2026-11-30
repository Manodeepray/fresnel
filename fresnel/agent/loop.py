"""The agent loop: model ↔ tools, with approval pauses, persisted as a session.

Hand-written rather than a framework, because the part that matters here is
FRESNEL-specific: *which* calls run immediately and which stop and wait for the
user. The loop itself is ~40 lines (``_drive``).

Autonomy levels (per session, switchable at any time):

- ``suggest``  the model only gets read tools; it can explain and propose in
  text, never change anything.
- ``ask``      (default) edit and act tools pause for approval.
- ``auto``     edits run immediately; act tools (launch / pause / stop) still ask.

A session is one JSON file under ``<home>/agent/``. It holds the provider-format
message list (what the model sees) and an event timeline (what the UI shows).
The API streams the timeline by polling the file's state, the same way run
metrics are streamed: no broker.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from fresnel.agent.providers import (
    Provider,
    ProviderError,
    Reply,
    ToolCall,
    make_provider,
)
from fresnel.agent.tools import (
    TOOLS,
    Tool,
    ToolError,
    Workspace,
    precheck,
    result_text,
)
from fresnel.errors import FresnelError
from fresnel.runtime.control import home_dir

ProviderFactory = Callable[[str | None, str | None], Provider]
Autonomy = Literal["suggest", "ask", "auto"]
AUTONOMY: tuple[Autonomy, ...] = ("suggest", "ask", "auto")
MAX_STEPS = 24
"""Model calls per user message before the loop stops and hands back."""

SYSTEM_PROMPT = """\
You are the agent inside FRESNEL, a node-graph IDE for training and \
interpretability experiments on small transformers.

How FRESNEL works:
- An experiment is a graph JSON: nodes (a registered type + params) and edges \
([node, port] -> [node, port]). Ports are typed; only matching types connect.
- A graph compiles to a plain Python script; launching a run compiles it and \
starts that script as a background process. There is no other way to run.
- Trainers (train.sft / train.dpo / train.grpo) chained model->model in one \
graph become stages of one pipeline run. Observers (logit lens, loggers) \
attach to a trainer's events port.
- Running processes are controlled only through pause (checkpoints first), \
resume and stop.

How to work:
- Call list_node_types before building or editing a graph; never invent node \
types, ports or params.
- After every edit, read the returned problems and fix them before saying a \
graph is ready.
- Keep runs small on this machine (CPU): a few hundred steps unless asked.
- Changing a graph and launching or stopping a run need the user's approval; \
the tool call will wait for it. If the user rejects a call, adjust, don't \
retry the same call.
- Be brief. Say what you did and what you saw, with numbers."""


@dataclass
class Event:
    seq: int
    kind: str
    """user | assistant | tool_call | tool_result | approval | error | info"""
    at: float
    data: dict[str, Any]


@dataclass
class Session:
    id: str
    title: str = "new session"
    autonomy: Autonomy = "ask"
    status: str = "idle"
    """idle | running | waiting (for approval) | error"""
    provider: str = ""
    """Provider kind (openrouter | openai | azure | custom). Empty = default."""
    model: str = ""
    """Model id (Azure: deployment). Empty = the provider's default. Both can
    change between turns: the message list is provider-neutral."""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    messages: list[dict[str, Any]] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    queue: list[dict[str, Any]] = field(default_factory=list)
    """Tool calls from the latest model turn not yet executed. The head is the
    one awaiting approval when ``status == "waiting"``."""

    def emit(self, kind: str, **data: Any) -> Event:
        event = Event(seq=len(self.events) + 1, kind=kind, at=time.time(), data=data)
        self.events.append(event)
        self.updated_at = event.at
        return event

    @property
    def pending(self) -> dict[str, Any] | None:
        return self.queue[0] if self.status == "waiting" and self.queue else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "autonomy": self.autonomy,
            "status": self.status,
            "provider": self.provider,
            "model": self.model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "events": len(self.events),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Session:
        raw = dict(raw)
        raw["events"] = [Event(**e) for e in raw.get("events", [])]
        return cls(**raw)


class SessionStore:
    """``<home>/agent/<id>.json``. One file per session, rewritten atomically."""

    def __init__(self, home: Path | str | None = None) -> None:
        self.root = home_dir(home) / "agent"
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, session_id: str) -> Path:
        if not session_id or not all(c.isalnum() or c in "-_" for c in session_id):
            raise FresnelError(f"invalid session id {session_id!r}")
        return self.root / f"{session_id}.json"

    def save(self, session: Session) -> None:
        path = self.path(session.id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(session.to_dict(), default=str), encoding="utf-8")
        tmp.replace(path)

    def get(self, session_id: str) -> Session:
        path = self.path(session_id)
        if not path.is_file():
            raise FresnelError(f"no agent session {session_id!r}")
        return Session.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(self) -> list[dict[str, Any]]:
        out = []
        for p in self.root.glob("*.json"):
            try:
                out.append(
                    Session.from_dict(
                        json.loads(p.read_text(encoding="utf-8"))
                    ).summary()
                )
            except (OSError, ValueError, TypeError):
                continue
        return sorted(out, key=lambda s: s["updated_at"], reverse=True)

    def delete(self, session_id: str) -> None:
        self.path(session_id).unlink(missing_ok=True)

    def create(
        self, autonomy: Autonomy = "ask", provider: str = "", model: str = ""
    ) -> Session:
        session = Session(
            id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4],
            autonomy=autonomy,
            provider=provider,
            model=model,
        )
        self.save(session)
        return session


def needs_approval(tool: Tool, autonomy: Autonomy) -> bool:
    if tool.risk == "read":
        return False
    if tool.risk == "act":
        return True
    return autonomy != "auto"


def tools_for(autonomy: Autonomy) -> list[Tool]:
    return [t for t in TOOLS.values() if autonomy != "suggest" or t.risk == "read"]


class Agent:
    """Drives sessions. Thread-safe per session: one turn at a time."""

    def __init__(
        self,
        provider: Provider | None = None,
        workspace: Workspace | None = None,
        store: SessionStore | None = None,
        factory: ProviderFactory = make_provider,
    ) -> None:
        """``provider`` pins one provider for every session (tests). Without
        it, each session's ``(provider, model)`` is built by ``factory``."""
        self.provider = provider
        self.factory = factory
        self._providers: dict[tuple[str, str], Provider] = {}
        self.ws = workspace or Workspace()
        self.store = store or SessionStore(self.ws.home)
        self._locks: dict[str, threading.Lock] = {}

    def _lock(self, session_id: str) -> threading.Lock:
        return self._locks.setdefault(session_id, threading.Lock())

    # -- entry points ----------------------------------------------------------

    def send(
        self, session_id: str, text: str, context: dict[str, Any] | None = None
    ) -> Session:
        """Add a user message and run until the model is done or needs approval."""
        with self._lock(session_id):
            session = self.store.get(session_id)
            if session.status == "waiting":
                raise FresnelError("answer the pending approval first")
            content = text
            if context and context.get("graph_id"):
                content += f"\n\n[canvas: graph_id={context['graph_id']!r}]"
            if not session.messages:
                session.messages.append({"role": "system", "content": SYSTEM_PROMPT})
                session.title = (
                    text.strip().splitlines()[0][:60] if text.strip() else session.title
                )
            session.messages.append({"role": "user", "content": content})
            session.emit("user", text=text, context=context or {})
            return self._drive(session)

    def resolve(self, session_id: str, approve: bool, note: str = "") -> Session:
        """Answer the pending approval, then carry on."""
        with self._lock(session_id):
            session = self.store.get(session_id)
            pending = session.pending
            if pending is None:
                raise FresnelError("nothing is waiting for approval")
            call = ToolCall(**pending)
            session.emit(
                "approval", call_id=call.id, name=call.name, approved=approve, note=note
            )
            session.queue.pop(0)
            if approve:
                self._execute(session, call)
            else:
                reason = f": {note}" if note else ""
                self._answer(
                    session,
                    call,
                    f"The user rejected this call{reason}. Do not retry it unchanged.",
                    ok=False,
                )
            session.status = "running"
            return self._drive(session)

    def set_autonomy(self, session_id: str, autonomy: Autonomy) -> Session:
        return self.configure(session_id, autonomy=autonomy)

    def configure(
        self,
        session_id: str,
        *,
        autonomy: Autonomy | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> Session:
        """Change a session's autonomy and/or provider and model."""
        if autonomy is not None and autonomy not in AUTONOMY:
            raise FresnelError(f"autonomy must be one of {AUTONOMY}")
        with self._lock(session_id):
            session = self.store.get(session_id)
            if autonomy is not None and autonomy != session.autonomy:
                session.autonomy = autonomy
                session.emit("info", text=f"autonomy → {autonomy}")
            if provider is not None and provider != session.provider:
                session.provider = provider
                session.model = model or ""  # a model id belongs to one provider
            elif model is not None and model != session.model:
                session.model = model
            else:
                provider = model = None
            if provider is not None or model is not None:
                label = f"{session.provider or 'default'}:{session.model or 'default'}"
                session.emit("info", text=f"model → {label}")
            self.store.save(session)
            return session

    def provider_for(self, session: Session) -> Provider:
        if self.provider is not None:
            return self.provider
        key = (session.provider, session.model)
        if key not in self._providers:
            self._providers[key] = self.factory(
                session.provider or None, session.model or None
            )
        return self._providers[key]

    # -- the loop --------------------------------------------------------------

    def _drive(self, session: Session) -> Session:
        session.status = "running"
        self.store.save(session)
        try:
            provider = self.provider_for(session)
            # Pin what "default" resolved to, so the session shows what ran.
            session.provider, session.model = provider.name, provider.model
            for _ in range(MAX_STEPS):
                # Finish the tool calls left from the last model turn first.
                if not self._drain(session):
                    return session  # waiting for approval
                reply = self._complete(session, provider)
                session.messages.append(self._assistant_message(reply))
                if reply.text:
                    session.emit("assistant", text=reply.text, usage=reply.usage)
                if not reply.tool_calls:
                    session.status = "idle"
                    return session
                session.queue = [asdict(c) for c in reply.tool_calls]
                self.store.save(session)
            session.emit(
                "info",
                text=f"stopped after {MAX_STEPS} model calls; send a message to continue",
            )
            session.status = "idle"
            return session
        except ProviderError as exc:
            session.emit("error", text=str(exc))
            session.status = "error"
            return session
        finally:
            self.store.save(session)

    def _drain(self, session: Session) -> bool:
        """Run queued calls until one needs approval. False = now waiting."""
        while session.queue:
            call = ToolCall(**session.queue[0])
            tool = TOOLS.get(call.name)
            usable = tool is not None and (
                session.autonomy != "suggest" or tool.risk == "read"
            )
            if usable and tool is not None and needs_approval(tool, session.autonomy):
                try:
                    precheck(self.ws, call.name, call.arguments)
                except FresnelError as exc:
                    session.queue.pop(0)
                    session.emit(
                        "tool_call",
                        call_id=call.id,
                        name=call.name,
                        arguments=call.arguments,
                        risk=tool.risk,
                        needs_approval=False,
                    )
                    self._answer(session, call, f"error: {exc}", ok=False)
                    self.store.save(session)
                    continue
                session.status = "waiting"
                session.emit(
                    "tool_call",
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                    risk=tool.risk,
                    needs_approval=True,
                )
                return False
            session.queue.pop(0)
            self._execute(session, call)
            self.store.save(session)
        return True

    def _execute(self, session: Session, call: ToolCall) -> None:
        tool = TOOLS.get(call.name)
        if tool is None or (session.autonomy == "suggest" and tool.risk != "read"):
            self._answer(
                session, call, f"unknown or unavailable tool {call.name!r}", ok=False
            )
            return
        if not any(
            e.kind == "tool_call" and e.data.get("call_id") == call.id
            for e in session.events
        ):
            session.emit(
                "tool_call",
                call_id=call.id,
                name=call.name,
                arguments=call.arguments,
                risk=tool.risk,
                needs_approval=False,
            )
        if (
            call.raw_arguments
            and not call.arguments
            and call.raw_arguments.strip() not in ("", "{}")
        ):
            self._answer(
                session,
                call,
                f"arguments were not valid JSON: {call.raw_arguments[:200]}",
                ok=False,
            )
            return
        try:
            result = tool.call(self.ws, call.arguments)
        except (ToolError, FresnelError) as exc:
            self._answer(session, call, f"error: {exc}", ok=False)
            return
        except Exception as exc:  # a tool bug must not kill the session
            self._answer(
                session, call, f"internal error: {type(exc).__name__}: {exc}", ok=False
            )
            return
        self._answer(session, call, result, ok=True)

    def _answer(
        self, session: Session, call: ToolCall, result: Any, *, ok: bool
    ) -> None:
        text = result_text(result)
        session.messages.append(
            {"role": "tool", "tool_call_id": call.id, "content": text}
        )
        session.emit(
            "tool_result",
            call_id=call.id,
            name=call.name,
            ok=ok,
            result=result if ok and len(text) < 4000 else text[:4000],
        )

    @staticmethod
    def _complete(session: Session, provider: Provider) -> Reply:
        tools = [t.schema() for t in tools_for(session.autonomy)]
        return provider.complete(session.messages, tools)

    @staticmethod
    def _assistant_message(reply: Reply) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": reply.text or None}
        if reply.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.raw_arguments or json.dumps(c.arguments),
                    },
                }
                for c in reply.tool_calls
            ]
        return message

"""LLM providers for the agent.

One protocol, ``Provider.complete(messages, tools) -> Reply``, and one real
implementation: an OpenAI-compatible ``/chat/completions`` client over httpx.
That one wire format covers four services, so the provider stays swappable
(ROADMAP Phase 7) without an SDK per vendor:

==========  ==========================================  =====================
kind        configured by (in ``.env``)                 models listed from
==========  ==========================================  =====================
openrouter  ``OPENROUTER_API_KEY``                      ``GET /models`` (tool-capable only)
openai      ``OPENAI_API_KEY``                          ``GET /models``
azure       ``AZURE_OPENAI_API_KEY`` +                  ``AZURE_OPENAI_DEPLOYMENTS``
            ``AZURE_OPENAI_ENDPOINT`` +                 (listing deployments needs
            ``AZURE_OPENAI_DEPLOYMENT``                 Azure management creds)
custom      ``FRESNEL_AGENT_BASE_URL``                  ``GET /models``
            (+ optional ``FRESNEL_AGENT_API_KEY``)
==========  ==========================================  =====================

Every configured service is available at once; each agent session picks a
``(provider, model)`` pair. ``FRESNEL_AGENT_PROVIDER`` / ``FRESNEL_AGENT_MODEL``
set the defaults. ``.env`` is loaded first if present (never committed: see
``.env.example``). ``ScriptedProvider`` replays canned replies for tests.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from fresnel.errors import FresnelError

OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENAI_URL = "https://api.openai.com/v1"
AZURE_API_VERSION = "2024-10-21"
KINDS = ("openrouter", "openai", "azure", "custom")
DEFAULT_MODELS = {"openrouter": "anthropic/claude-sonnet-4.5", "openai": "gpt-4.1"}


class ProviderError(FresnelError):
    """No key, a bad response, or the provider refused the request."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    """As the model sent it, so a parse failure can be shown back to it."""


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    name: str
    model: str

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply: ...


def load_env(start: Path | None = None) -> None:
    """Load the nearest ``.env`` (cwd upwards). Existing env vars win."""
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:  # the agent extra isn't installed; env vars still work
        return
    path = find_dotenv(str(start / ".env")) if start else find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)


def _env(env: dict[str, str] | None) -> dict[str, str]:
    if env is None:
        load_env()
        return dict(os.environ)
    return env


def _split(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


@dataclass(frozen=True)
class ProviderConfig:
    kind: str
    api_key: str
    base_url: str
    model: str
    """Default model id (Azure: default deployment name)."""
    api_version: str = ""
    models: tuple[str, ...] = ()
    """Models known from config (Azure deployments); others come from the API."""

    @property
    def label(self) -> str:
        return self.kind

    def with_model(self, model: str | None) -> ProviderConfig:
        return replace(self, model=model) if model else self

    def chat_url(self) -> str:
        if self.kind == "azure":
            return (
                f"{self.base_url}/openai/deployments/{self.model}/chat/completions"
                f"?api-version={self.api_version}"
            )
        return f"{self.base_url}/chat/completions"

    def headers(self) -> dict[str, str]:
        if self.kind == "azure":
            return {"api-key": self.api_key}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if self.kind == "openrouter":
            headers["X-Title"] = "FRESNEL"  # shows up on the OpenRouter dashboard
        return headers

    @classmethod
    def from_env(
        cls, env: dict[str, str] | None = None, kind: str | None = None
    ) -> ProviderConfig:
        """The config for ``kind``, or the default provider."""
        env = _env(env)
        available = configured(env)
        if not available:
            raise ProviderError(
                "no provider configured: set OPENROUTER_API_KEY, OPENAI_API_KEY "
                "or AZURE_OPENAI_* in .env (copy .env.example) and restart the server"
            )
        if kind:
            if kind not in available:
                raise ProviderError(
                    f"provider {kind!r} is not configured (have: {', '.join(available)})"
                )
            return available[kind]
        preferred = env.get("FRESNEL_AGENT_PROVIDER", "")
        return available.get(preferred) or next(iter(available.values()))


# Accepted spellings, so a .env written for the `openai` library's AzureOpenAI
# client works as is. Matching ignores case and underscores
# (azure_open_ai_api_key == AZURE_OPENAI_API_KEY).
AZURE_ALIASES = {
    "key": ("AZURE_OPENAI_API_KEY", "AZURE_API_KEY", "AZURE_OPENAI_KEY"),
    "endpoint": ("AZURE_OPENAI_ENDPOINT", "AZURE_ENDPOINT", "AZURE_OPENAI_BASE_URL"),
    "version": (
        "AZURE_OPENAI_API_VERSION",
        "OPENAI_API_VERSION",
        "AZURE_API_VERSION",
        "API_VERSION",
    ),
    "deployment": (
        "AZURE_OPENAI_DEPLOYMENT",
        "AZURE_OPENAI_DEPLOYMENT_NAME",
        "AZURE_DEPLOYMENT",
        "AZURE_DEPLOYMENT_NAME",
        "AZURE_OPENAI_MODEL",
    ),
    "deployments": ("AZURE_OPENAI_DEPLOYMENTS", "AZURE_DEPLOYMENTS"),
}


def _norm(name: str) -> str:
    return name.upper().replace("_", "")


def _azure_env(env: dict[str, str]) -> dict[str, str]:
    by_norm: dict[str, str] = {}
    for k, v in env.items():
        if v and v.strip():
            by_norm.setdefault(_norm(k), v.strip().strip("\"'"))
    return {
        field: next((by_norm[_norm(n)] for n in names if _norm(n) in by_norm), "")
        for field, names in AZURE_ALIASES.items()
    }


def _azure_base(endpoint: str) -> str:
    """The endpoint as the `openai` library's AzureOpenAI uses it: requests go
    to `<endpoint>/openai/deployments/<name>/...`. Only a trailing `/openai` or
    `/openai/deployments/...` pasted from the portal is dropped; hosts and
    gateway path prefixes (internal proxies) are kept as given."""
    endpoint = endpoint.rstrip("/")
    parts = urlsplit(endpoint)
    path = parts.path
    cut = path.find("/openai/deployments")
    if cut >= 0:
        path = path[:cut]
    elif path.endswith("/openai"):
        path = path[: -len("/openai")]
    return urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")


def configured(env: dict[str, str] | None = None) -> dict[str, ProviderConfig]:
    """Every provider with credentials in the environment, in preference order."""
    env = _env(env)
    default_model = env.get("FRESNEL_AGENT_MODEL", "")
    preferred = env.get("FRESNEL_AGENT_PROVIDER", "")
    out: dict[str, ProviderConfig] = {}

    def model_for(kind: str, fallback: str) -> str:
        # FRESNEL_AGENT_MODEL belongs to the default provider only: an
        # OpenRouter id like "anthropic/..." means nothing to OpenAI.
        return (
            default_model if default_model and (preferred in ("", kind)) else fallback
        )

    if env.get("OPENROUTER_API_KEY"):
        out["openrouter"] = ProviderConfig(
            "openrouter",
            env["OPENROUTER_API_KEY"],
            OPENROUTER_URL,
            model_for("openrouter", DEFAULT_MODELS["openrouter"]),
        )
        preferred = preferred or "openrouter"
    if env.get("OPENAI_API_KEY"):
        out["openai"] = ProviderConfig(
            "openai",
            env["OPENAI_API_KEY"],
            OPENAI_URL,
            model_for("openai", DEFAULT_MODELS["openai"]),
        )
        preferred = preferred or "openai"
    az = _azure_env(env)
    if az["key"] and az["endpoint"]:
        deployments = _split(az["deployments"])
        default = az["deployment"] or (deployments[0] if deployments else "")
        # No deployment named: still offer Azure; the user types the
        # deployment name in the model box (the chat call says so if empty).
        out["azure"] = ProviderConfig(
            "azure",
            az["key"],
            _azure_base(az["endpoint"]),
            model_for("azure", default),
            api_version=az["version"] or AZURE_API_VERSION,
            models=tuple(dict.fromkeys(d for d in (default, *deployments) if d)),
        )
        preferred = preferred or "azure"
    if env.get("FRESNEL_AGENT_BASE_URL"):
        out["custom"] = ProviderConfig(
            "custom",
            env.get("FRESNEL_AGENT_API_KEY", ""),
            env["FRESNEL_AGENT_BASE_URL"].rstrip("/"),
            model_for("custom", ""),
        )
    return out


def describe_config(env: dict[str, str] | None = None) -> dict[str, Any]:
    """What the UI shows: which providers exist and their default models. Never keys."""
    env = _env(env)
    available = configured(env)
    if not available:
        return {
            "configured": False,
            "error": "no provider configured: set OPENROUTER_API_KEY, OPENAI_API_KEY "
            "or AZURE_OPENAI_* in .env (copy .env.example) and restart the server",
            "providers": [],
        }
    default = ProviderConfig.from_env(env)
    return {
        "configured": True,
        "provider": default.kind,
        "model": default.model,
        "providers": [
            {"kind": c.kind, "model": c.model, "models": list(c.models)}
            for c in available.values()
        ],
    }


def parse_models(kind: str, data: dict[str, Any]) -> list[dict[str, Any]]:
    """A ``GET /models`` body as ``[{id, name, context, tools}]``.

    OpenRouter says which models accept tools (``supported_parameters``); only
    those can drive the agent, so the rest are dropped. OpenAI's list has no
    such flag, so everything is returned and chat-unsuitable ids (embeddings,
    audio, image) are filtered by name.
    """
    out: list[dict[str, Any]] = []
    for m in data.get("data") or []:
        mid = m.get("id")
        if not isinstance(mid, str):
            continue
        params = m.get("supported_parameters")
        if kind == "openrouter" and isinstance(params, list) and "tools" not in params:
            continue
        if kind == "openai" and any(
            bad in mid
            for bad in (
                "embedding",
                "whisper",
                "tts",
                "dall-e",
                "moderation",
                "image",
                "audio",
                "realtime",
                "transcribe",
                "search",
            )
        ):
            continue
        out.append(
            {
                "id": mid,
                "name": m.get("name") or mid,
                "context": m.get("context_length"),
                "tools": True if isinstance(params, list) else None,
            }
        )
    return sorted(out, key=lambda m: m["id"])


def list_models(
    kind: str | None = None,
    env: dict[str, str] | None = None,
    get: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Models the provider offers. Makes one network call except for Azure,
    whose deployments come from config. ``get`` is injectable for tests."""
    cfg = ProviderConfig.from_env(env, kind)
    if cfg.kind == "azure":
        return [
            {"id": d, "name": d, "context": None, "tools": None} for d in cfg.models
        ]
    if get is None:
        import httpx

        get = httpx.get
    try:
        response = get(f"{cfg.base_url}/models", headers=cfg.headers(), timeout=30.0)
    except Exception as exc:
        raise ProviderError(f"{cfg.kind}: could not list models: {exc}") from exc
    if response.status_code >= 400:
        raise ProviderError(f"{cfg.kind} {response.status_code}: {response.text[:300]}")
    return parse_models(cfg.kind, response.json())


class OpenAICompatible:
    """Chat Completions with tool calling, over plain httpx."""

    def __init__(self, config: ProviderConfig, *, timeout: float = 120.0) -> None:
        if not config.model:
            raise ProviderError(
                "azure: no deployment chosen; type your deployment name in the model "
                "box, or set AZURE_OPENAI_DEPLOYMENT in .env"
                if config.kind == "azure"
                else f"{config.kind}: no model chosen"
            )
        self.config = config
        self.name = config.kind
        self.model = config.model
        self.timeout = timeout

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        import httpx

        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        try:
            response = httpx.post(
                self.config.chat_url(),
                json=body,
                headers=self.config.headers(),
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name}: {exc}") from exc
        if response.status_code >= 400:
            raise ProviderError(
                f"{self.name} {response.status_code}: {response.text[:500]}"
            )
        return parse_reply(response.json())


def content_text(content: Any) -> str:
    """Message content as plain text. Some deployments (Azure, newer API
    versions) send a list of parts (`[{"type": "text", "text": ...}]`)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text") or "") if isinstance(p, dict) else str(p) for p in content
        )
    return str(content)


def parse_reply(data: dict[str, Any]) -> Reply:
    """A ``/chat/completions`` response body as a ``Reply``."""
    if "error" in data:
        raise ProviderError(str(data["error"]))
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"unexpected response: {json.dumps(data)[:300]}") from exc
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        fn = raw.get("function", {})
        text = fn.get("arguments") or "{}"
        try:
            args = json.loads(text)
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        calls.append(
            ToolCall(
                id=raw.get("id", ""),
                name=fn.get("name", ""),
                arguments=args,
                raw_arguments=text,
            )
        )
    return Reply(
        text=content_text(message.get("content")),
        tool_calls=calls,
        usage=data.get("usage") or {},
    )


class ScriptedProvider:
    """Replays a fixed list of replies. For tests and offline demos: no network."""

    name = "scripted"
    model = "scripted"

    def __init__(self, replies: Iterable[Reply]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            return Reply(text="(script exhausted)")
        return self.replies.pop(0)


def make_provider(kind: str | None = None, model: str | None = None) -> Provider:
    """A live provider for ``kind`` (default: the preferred one) and ``model``."""
    return OpenAICompatible(ProviderConfig.from_env(kind=kind).with_model(model))


def default_provider() -> Provider:
    return make_provider()

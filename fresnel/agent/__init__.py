"""The in-app agent (ROADMAP Phases 6-7, v0).

Public entry points:

- ``Agent``          the loop; ``send`` / ``resolve`` / ``set_autonomy``
- ``SessionStore``   sessions as JSON under ``<home>/agent/``
- ``TOOLS``          the tool surface (same functions the UI and CLI use)
- ``PROFILES``       agent kinds (general, inspect, planner): role + tools + skills
- ``make_provider`` / ``describe_config`` / ``list_models``  OpenRouter, OpenAI,
  Azure OpenAI or any OpenAI-compatible server, configured in ``.env``

Nothing here is imported by the core (``graph/``, ``nodes/``, ``registry``).
See ``docs/agent.md``.
"""

from fresnel.agent.loop import AUTONOMY, Agent, Session, SessionStore
from fresnel.agent.profiles import PROFILES, Profile, get_profile, register_profile
from fresnel.agent.providers import (
    Provider,
    ProviderError,
    Reply,
    ScriptedProvider,
    ToolCall,
    configured,
    default_provider,
    describe_config,
    list_models,
    make_provider,
)
from fresnel.agent.tools import TOOLS, Workspace

__all__ = [
    "AUTONOMY",
    "PROFILES",
    "TOOLS",
    "Agent",
    "Profile",
    "Provider",
    "ProviderError",
    "Reply",
    "ScriptedProvider",
    "Session",
    "SessionStore",
    "ToolCall",
    "Workspace",
    "configured",
    "default_provider",
    "describe_config",
    "get_profile",
    "list_models",
    "make_provider",
    "register_profile",
]

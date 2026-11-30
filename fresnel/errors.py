"""Exception hierarchy.

Everything FRESNEL raises deliberately descends from `FresnelError`, so a host
application can catch one type. The split below mirrors *when* each failure
happens, because that determines who can fix it:

* `SpecError`    -- at import time. A node declaration is malformed. Developer bug.
* `GraphError`   -- loading a graph file. Bad JSON or unknown node type. Usually a
                    version skew between a saved graph and the installed package.
* `ValidationError` -- a graph is well-formed but not runnable. User wiring mistake;
                    carries `node_id`/`port` so the canvas can highlight it.
* `CompileError` -- validation passed but codegen could not proceed. Our bug.
"""

from __future__ import annotations


class FresnelError(Exception):
    """Base class for every error FRESNEL raises on purpose."""


class SpecError(FresnelError):
    """A node declaration is malformed. Raised at import/registration time."""


class RegistryError(FresnelError):
    """Node type lookup failed, or a duplicate type was registered."""


class GraphError(FresnelError):
    """A graph document could not be loaded."""


class ParamError(FresnelError):
    """A param value violates its `ParamSpec`."""


class ValidationError(FresnelError):
    """A graph is structurally invalid.

    `node_id` and `port` are optional so the canvas can highlight the exact
    element at fault instead of showing a bare message.
    """

    def __init__(
        self,
        message: str,
        *,
        node_id: str | None = None,
        port: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.node_id = node_id
        self.port = port

    def __str__(self) -> str:
        where = ""
        if self.node_id and self.port:
            where = f" [{self.node_id}.{self.port}]"
        elif self.node_id:
            where = f" [{self.node_id}]"
        return f"{self.message}{where}"


class CompileError(FresnelError):
    """Codegen failed on a graph that passed validation."""


class ControlError(FresnelError):
    """A run control command could not be delivered or applied."""

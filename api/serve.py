"""One process, one port: the API under `/api` and the built UI at `/`.

    fresnel serve                         # http://127.0.0.1:8000, loopback only
    fresnel serve --host 0.0.0.0          # prints a token URL; token required

Why a second entry point next to `uvicorn api.main:app`: on a remote GPU box
you want one port to forward over SSH and no Node.js install. The UI calls
`/api/...` exactly as it does behind the Vite dev proxy, so nothing in the UI
knows which way it is being served.

Security model (this API can launch Python, so treat it like a shell):

- **Loopback (default).** Only processes on this machine (or an SSH tunnel)
  can connect. A `Host` header check rejects DNS-rebinding, where a web page
  you visit tries to reach `localhost:8000` under its own domain name.
- **Any other host.** A token is required: `Authorization: Bearer <t>`, a
  `fresnel_token` cookie, or `?token=<t>` once (which sets the cookie and
  redirects). WebSockets carry the cookie, so the live stream is covered too.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Awaitable, Callable, MutableMapping
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api.main import app as api_app

UI_DIST = Path(__file__).resolve().parents[1] / "ui" / "dist"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
COOKIE = "fresnel_token"

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class TokenGate:
    """ASGI middleware: every HTTP request and WebSocket needs the token."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.token = token

    def _ok(self, value: str | None) -> bool:
        return value is not None and hmac.compare_digest(value, self.token)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        auth = headers.get("authorization", "")
        bearer = auth[7:] if auth.lower().startswith("bearer ") else None
        cookie = SimpleCookie(headers.get("cookie", ""))
        from_cookie = cookie[COOKIE].value if COOKIE in cookie else None
        query = dict(parse_qsl(scope.get("query_string", b"").decode()))

        if self._ok(bearer) or self._ok(from_cookie):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "http" and self._ok(query.get("token")):
            # First visit from the printed URL: remember the token in a cookie
            # and drop it from the address bar.
            rest = urlencode({k: v for k, v in query.items() if k != "token"})
            location = scope.get("path", "/") + (f"?{rest}" if rest else "")
            await send(
                {
                    "type": "http.response.start",
                    "status": 303,
                    "headers": [
                        (b"location", location.encode()),
                        (
                            b"set-cookie",
                            f"{COOKIE}={self.token}; Path=/; HttpOnly; SameSite=Strict".encode(),
                        ),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await PlainTextResponse("token required", status_code=401)(scope, receive, send)


def create_app(
    *, token: str | None = None, loopback: bool = True, ui_dist: Path | None = UI_DIST
) -> Any:
    """The combined app. Returned as an ASGI callable (possibly wrapped)."""
    root = FastAPI(title="FRESNEL", docs_url=None, redoc_url=None, openapi_url=None)
    root.mount("/api", api_app)
    if ui_dist is not None and (ui_dist / "index.html").is_file():
        root.mount("/", StaticFiles(directory=ui_dist, html=True), name="ui")
    else:

        @root.get("/")
        def no_ui() -> PlainTextResponse:
            return PlainTextResponse(
                "The API is up at /api, but the UI is not built.\n"
                "Build it once: cd ui && npm install && npm run build\n"
            )

    app: Any = root
    if loopback and token is None:
        app = TrustedHostMiddleware(
            app, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "::1"]
        )
    if token is not None:
        app = TokenGate(app, token)
    return app


def serve(host: str = "127.0.0.1", port: int = 8000, token: str | None = None) -> None:
    import uvicorn

    loopback = host in LOOPBACK
    if not loopback and token is None:
        token = secrets.token_urlsafe(24)
    shown = "localhost" if loopback else host
    url = f"http://{shown}:{port}/" + (f"?token={token}" if token else "")
    print(f"FRESNEL on {url}", flush=True)
    if loopback:
        print(
            f"  remote box? on your laptop: ssh -N -L {port}:localhost:{port} <gpu-host>"
        )
    else:
        print("  token required; keep this URL private", flush=True)
    if not (UI_DIST / "index.html").is_file():
        print("  UI not built yet: cd ui && npm install && npm run build", flush=True)
    uvicorn.run(create_app(token=token, loopback=loopback), host=host, port=port)


__all__ = ["TokenGate", "create_app", "serve"]

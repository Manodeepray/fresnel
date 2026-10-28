"""
WebSocket connection manager.

Keeps track of active WebSocket clients per run_id.
Redis subscriber pushes metric events → manager broadcasts to all connected UIs.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from typing import Any

from fastapi import WebSocket

log = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self) -> None:
        # run_id → set of active WebSocket connections
        self._connections: dict[str, set[WebSocket]] = defaultdict(set)

    async def connect(self, run_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._connections[run_id].add(ws)
        log.debug("WS connected: run=%s  total=%d", run_id, len(self._connections[run_id]))

    def disconnect(self, run_id: str, ws: WebSocket) -> None:
        self._connections[run_id].discard(ws)
        if not self._connections[run_id]:
            del self._connections[run_id]

    async def broadcast(self, run_id: str, payload: dict[str, Any]) -> None:
        """Send payload to all clients watching run_id. Dead sockets are cleaned up."""
        dead: list[WebSocket] = []
        for ws in list(self._connections.get(run_id, [])):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(run_id, ws)

    def active_runs(self) -> list[str]:
        return list(self._connections.keys())


# Singleton used by routers and the Redis subscriber
manager = ConnectionManager()


async def redis_subscriber(redis_url: str, channel_prefix: str = "proceduralinterp:metrics") -> None:
    """
    Long-running coroutine. Subscribes to Redis pub/sub and fans out to WebSocket clients.
    Start this in the FastAPI lifespan context.
    """
    try:
        import redis.asyncio as aioredis
    except ImportError:
        log.warning("redis[asyncio] not installed — live streaming disabled")
        return

    r = aioredis.from_url(redis_url, decode_responses=True)
    pubsub = r.pubsub()
    await pubsub.psubscribe(f"{channel_prefix}:*")
    log.info("Redis subscriber listening on %s:*", channel_prefix)

    async for message in pubsub.listen():
        if message["type"] != "pmessage":
            continue
        try:
            # channel = "proceduralinterp:metrics:<run_id>"
            run_id = message["channel"].split(":")[-1]
            payload = json.loads(message["data"])
            await manager.broadcast(run_id, payload)
        except Exception as e:
            log.debug("Redis subscriber error: %s", e)

"""
ProceduralInterp FastAPI application.

Start with:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .db.duckdb import close_conn
from .db.postgres import close_pool
from .routers import experiments, metrics
from .websocket.manager import redis_subscriber

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    # Start Redis → WebSocket fan-out in background
    subscriber_task = asyncio.create_task(
        redis_subscriber(settings.redis_url),
        name="redis_subscriber",
    )
    log.info("ProceduralInterp API started")

    yield

    subscriber_task.cancel()
    close_conn()
    await close_pool()
    log.info("ProceduralInterp API shut down")


app = FastAPI(
    title="ProceduralInterp",
    description="Mechanistic interpretability IDE — training + inference",
    version="0.1.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(experiments.router)
app.include_router(metrics.router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

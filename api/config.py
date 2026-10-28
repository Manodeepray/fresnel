"""
API configuration via environment variables.
All settings have sane defaults for local development.
"""

from __future__ import annotations
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Database
    postgres_url: str = "postgresql://localhost:5432/proceduralinterp"
    duckdb_path: str = "proceduralinterp_metrics.duckdb"

    # Redis
    redis_url: str = "redis://localhost:6379"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # Session manager
    sessions_db_path: str = "sessions.db"
    logs_dir: str = "logs"

    # LLM Judge
    anthropic_api_key: str = ""
    judge_model: str = "claude-sonnet-4-6"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()

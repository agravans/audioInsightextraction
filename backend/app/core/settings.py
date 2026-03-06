"""Application settings using pydantic-settings."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).parent.parent.parent.parent  # audioInsightextraction/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── App ──────────────────────────────────────────────────────────────────
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    frontend_url: str = "http://localhost:3000"
    version: str = "0.1.0"

    # ─── Security ─────────────────────────────────────────────────────────────
    key_encryption_secret: str = Field(default="")

    # ─── Database ─────────────────────────────────────────────────────────────
    database_url: str = f"sqlite+aiosqlite:///{REPO_ROOT}/data/studio.db"

    # ─── Storage ──────────────────────────────────────────────────────────────
    artifacts_dir: str = str(REPO_ROOT / "artifacts")

    # ─── Configs ──────────────────────────────────────────────────────────────
    configs_dir: str = str(REPO_ROOT / "configs")

    # ─── Local Models ─────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_chat_model: str = "deepseek-r1:1.5b"
    ollama_default_embed_model: str = "nomic-embed-text"
    whisper_model_size: str = "base"
    whisper_compute_type: str = "int8"
    whisper_device: str = "cpu"

    # ─── HuggingFace ──────────────────────────────────────────────────────────
    hf_token: str = ""

    # ─── API Keys (dev override; prod uses /keys endpoint) ────────────────────
    openai_api_key: str = ""
    deepgram_api_key: str = ""
    assemblyai_api_key: str = ""

    # ─── Worker ───────────────────────────────────────────────────────────────
    worker_poll_interval_sec: float = 2.0
    worker_max_concurrent: int = 1

    # ─── Redis (production) ───────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    @property
    def artifacts_path(self) -> Path:
        p = Path(self.artifacts_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def configs_path(self) -> Path:
        return Path(self.configs_dir)

    @property
    def is_dev(self) -> bool:
        return self.app_env == "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

"""Settings, read from the environment.

Defaults are chosen so that ``uvicorn citebound.api.app:app`` works on a laptop
with nothing installed and no keys set: SQLite on disk, the deterministic local
embedder, and extractive answering. Every one of those is a development default
and :meth:`Settings.production_warnings` says so out loud.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingBackend = Literal["hashing", "openai"]
AnswerBackend = Literal["extractive", "openai", "anthropic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CITEBOUND_", env_file=".env", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./citebound.db"

    #: Comma-separated ``key:tenant`` pairs, for example
    #: ``"sk-acme...:acme,sk-globex...:globex"``. A bare key with no colon maps
    #: to the ``default`` tenant. Empty disables authentication entirely, which
    #: is only sane on a laptop; production_warnings complains about it.
    api_keys: str = ""

    embedding_backend: EmbeddingBackend = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 512
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    answer_backend: AnswerBackend = "extractive"
    answer_model: str = "gpt-4o-mini"

    chunk_tokens: int = Field(default=320, ge=32, le=4000)
    chunk_overlap_tokens: int = Field(default=64, ge=0)

    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    max_context_chunks: int = Field(default=8, ge=1, le=50)

    #: Fused-rank score below which a passage is not considered evidence.
    relevance_floor: float = Field(default=0.0, ge=0.0)

    worker_batch_size: int = Field(default=4, ge=1)
    worker_poll_seconds: float = Field(default=1.0, gt=0)

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def overlap_must_be_smaller_than_the_chunk(cls, value: int, info: object) -> int:
        # Equal or larger overlap means the window never advances and chunking
        # loops forever. Caught here rather than as a hang at ingestion time.
        data = getattr(info, "data", {})
        size = data.get("chunk_tokens")
        if size is not None and value >= size:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_tokens")
        return value

    @property
    def api_key_map(self) -> dict[str, str]:
        """API key to tenant id."""
        mapping: dict[str, str] = {}
        for entry in self.api_keys.split(","):
            entry = entry.strip()
            if not entry:
                continue
            key, _, tenant = entry.partition(":")
            key = key.strip()
            if key:
                mapping[key] = tenant.strip() or "default"
        return mapping

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key_map)

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql", "postgres"))

    def production_warnings(self) -> list[str]:
        """Development defaults that should not survive a deployment.

        Surfaced on ``/readyz`` rather than only logged at startup, because a
        line in a log at boot is not something anyone reads six months later.
        """
        warnings: list[str] = []
        if not self.auth_enabled:
            warnings.append("no API keys configured: every request is unauthenticated")
        if not self.is_postgres:
            warnings.append(
                "SQLite backend: vector search is a full scan and there is no concurrency"
            )
        if self.embedding_backend == "hashing":
            warnings.append(
                "hashing embedder: lexical-strength retrieval only, no semantic matching"
            )
        if self.answer_backend == "extractive":
            warnings.append("extractive answering: passages are quoted, not synthesised")
        return warnings


@lru_cache
def get_settings() -> Settings:
    return Settings()

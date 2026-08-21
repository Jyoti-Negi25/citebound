"""Embedding backends, chosen by configuration."""

from __future__ import annotations

from citebound.config import Settings, get_settings
from citebound.embeddings.base import Embedder, normalise
from citebound.embeddings.hashing import HashingEmbedder, tokenize

__all__ = ["Embedder", "HashingEmbedder", "build_embedder", "normalise", "tokenize"]


def build_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    if settings.embedding_backend == "openai":
        from citebound.embeddings.openai import OpenAIEmbedder

        return OpenAIEmbedder(
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_key=settings.openai_api_key,
        )
    return HashingEmbedder(dimensions=settings.embedding_dimensions)

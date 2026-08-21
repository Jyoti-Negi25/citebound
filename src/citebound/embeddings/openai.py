"""OpenAI embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np

from citebound.embeddings.base import Embedder, normalise
from citebound.errors import DependencyMissing

#: The API rejects oversized batches, and one 3000-chunk document would be one.
MAX_BATCH = 96


class OpenAIEmbedder(Embedder):
    """Calls the embeddings endpoint, in batches, and re-normalises.

    The API already returns unit-length vectors, but ``dimensions`` truncation
    (the Matryoshka property of the -3 models) does not preserve that: a
    truncated vector is shorter than unit length. Re-normalising here keeps the
    contract in :class:`~citebound.embeddings.base.Embedder` true regardless.
    """

    name = "openai"

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: int = 512,
        *,
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        super().__init__(dimensions)
        self.model = model
        self._client = client if client is not None else self._make_client(api_key)

    @staticmethod
    def _make_client(api_key: str | None) -> Any:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise DependencyMissing("OpenAI embeddings", "openai", "openai") from exc
        return openai.OpenAI(api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), MAX_BATCH):
            batch = texts[start : start + MAX_BATCH]
            # The API rejects an empty string, which a chunk should never be but
            # a caller might pass. A single space embeds fine and costs nothing.
            payload = [text if text.strip() else " " for text in batch]
            response = self._client.embeddings.create(
                model=self.model, input=payload, dimensions=self.dimensions
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(
                normalise(np.asarray(item.embedding, dtype=np.float64)).tolist() for item in ordered
            )
        return vectors

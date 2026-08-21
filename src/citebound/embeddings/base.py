"""The embedding interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Turns text into unit-length vectors.

    Unit length is part of the contract, not an implementation detail. Cosine
    similarity on normalised vectors is a dot product, pgvector's ``<#>``
    operator is a negative inner product, and both the Postgres and the
    in-process backends rely on that equivalence. An embedder that returned
    unnormalised vectors would silently make document length a relevance signal.
    """

    name: str = "embedder"

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query.

        Separate from the document path because some providers want a different
        prefix or endpoint for queries, even when the default is the same call.
        """
        return self.embed_documents([text])[0]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(dimensions={self.dimensions})"


def normalise(vector: np.ndarray) -> np.ndarray:
    """Scale to unit length, leaving an all-zero vector alone.

    A zero vector happens for empty or all-stopword input. Dividing by its norm
    would produce NaNs that then poison every similarity score it touches.
    """
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0.0 else vector / norm

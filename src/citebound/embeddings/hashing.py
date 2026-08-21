"""A deterministic embedder that needs no API key and no model download.

This exists so the service runs end to end with nothing configured: tests, CI,
a laptop, a demo. It uses the hashing trick over word unigrams and bigrams, with
signed buckets so collisions cancel on average rather than accumulating.

Be clear about what it is. It matches on shared vocabulary, so it will find
"refund window" from "refund period" only because both contain "refund". It has
no idea that "reimbursement" is related to either. Retrieval quality with this
backend is roughly lexical, which is exactly why the hybrid retriever runs BM25
alongside it and why ``/readyz`` warns when it is in use.
"""

from __future__ import annotations

import hashlib
import math
import re
from itertools import pairwise

import numpy as np

from citebound.embeddings.base import Embedder, normalise

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbedder(Embedder):
    """Feature hashing over unigrams and bigrams.

    Args:
        dimensions: Output width. Collisions fall roughly as 1/d.
        use_bigrams: Include adjacent word pairs, which gives a little word-order
            sensitivity ("service level agreement" versus three loose words).
        seed: Mixed into every hash so two instances with different seeds
            produce unrelated spaces. Stored vectors are only comparable to
            queries embedded with the same seed *and* the same dimension.
    """

    name = "hashing"

    def __init__(self, dimensions: int = 512, *, use_bigrams: bool = True, seed: int = 0) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        super().__init__(dimensions)
        self.use_bigrams = use_bigrams
        self.seed = seed
        self._prefix = f"{seed}:".encode()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text).tolist() for text in texts]

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float64)
        tokens = tokenize(text)
        if not tokens:
            return vector

        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        if self.use_bigrams:
            for left, right in pairwise(tokens):
                key = f"{left}_{right}"
                counts[key] = counts.get(key, 0) + 1

        for feature, count in counts.items():
            bucket, sign = self._bucket(feature)
            # Sublinear term frequency: a word repeated fifty times is unusual,
            # but not fifty times as informative as one seen once.
            vector[bucket] += sign * (1.0 + math.log(count))

        return normalise(vector)

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(self._prefix + feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        # The low bit picks the sign; the rest picks the bucket. Signed hashing
        # makes collisions cancel in expectation instead of always adding.
        return (value >> 1) % self.dimensions, 1.0 if value & 1 else -1.0

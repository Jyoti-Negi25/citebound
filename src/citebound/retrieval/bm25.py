"""Okapi BM25.

Written out rather than pulled in, for two reasons. The Postgres path uses
``ts_rank_cd`` and the SQLite path uses this, and having the second one be
readable makes the difference between them explainable instead of mysterious.
And BM25 is about forty lines; the interesting part is the two parameters, which
a dependency would hide.

    score(q, d) = sum over terms t in q of
        IDF(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))

``k1`` controls how fast term frequency saturates: a term appearing ten times in
a passage is more relevant than once, but nowhere near ten times as relevant.
``b`` controls length normalisation, from 0 (ignore length entirely) to 1
(divide it out fully). The usual 1.2 / 0.75 defaults are what search engines
converged on and they hold up on document chunks.

Two things this deliberately does not do, both pinned by tests so nobody
discovers them by surprise:

*No stemming.* ``refund`` does not match ``refunds``. Adding a stemmer means
either a dependency or a hand-rolled Porter implementation that will be subtly
wrong on the corpus it matters for, and the vector side of the hybrid already
covers most of the gap. Postgres deployments get stemming for free, because
``to_tsvector('english', ...)`` does it, which is one more reason the two
lexical backends are fused by rank rather than by score.

*No stop-word list.* IDF already drives common terms toward zero weight. It does
not drive them all the way there, so a passage that repeats a common word many
times can still outrank a short passage on a query made only of common words.
Saturation bounds how much it wins by, and in practice a query of nothing but
stop words is not a query worth optimising for.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from citebound.embeddings import tokenize


@dataclass(frozen=True, slots=True)
class Scored:
    doc_id: str
    score: float


class BM25Index:
    """An in-memory inverted index over chunk text.

    Built per tenant and cached by the store. It is a full in-process index, so
    it is bounded by memory and rebuilt on write; the Postgres backend uses the
    database's own full-text index instead and does not build this at all.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must not be negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self._postings: dict[str, list[tuple[str, int]]] = {}
        self._lengths: dict[str, int] = {}
        self._total_length = 0

    @classmethod
    def build(cls, documents: Iterable[tuple[str, str]], **kwargs: float) -> BM25Index:
        index = cls(**kwargs)  # type: ignore[arg-type]
        for doc_id, text in documents:
            index.add(doc_id, text)
        return index

    @property
    def size(self) -> int:
        return len(self._lengths)

    @property
    def average_length(self) -> float:
        return self._total_length / self.size if self.size else 0.0

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        if doc_id in self._lengths:
            raise ValueError(f"document {doc_id!r} is already indexed")
        self._lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)
        for term, count in Counter(tokens).items():
            self._postings.setdefault(term, []).append((doc_id, count))

    def idf(self, term: str) -> float:
        """Robertson-Sparck Jones IDF with the usual +0.5 smoothing.

        The ``+1`` inside the log keeps this non-negative. Without it, a term
        present in more than half the corpus gets a *negative* weight, and a
        passage can be penalised for containing a query word, which is not
        something anyone wants to explain to a user.
        """
        containing = len(self._postings.get(term, ()))
        if containing == 0:
            return 0.0
        return math.log(1.0 + (self.size - containing + 0.5) / (containing + 0.5))

    def search(self, query: str, limit: int = 20) -> list[Scored]:
        if self.size == 0:
            return []
        terms = tokenize(query)
        if not terms:
            return []

        average = self.average_length or 1.0
        scores: dict[str, float] = {}
        for term in set(terms):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            if idf <= 0.0:
                continue
            for doc_id, frequency in postings:
                length = self._lengths[doc_id]
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / average)
                scores[doc_id] = (
                    scores.get(doc_id, 0.0) + idf * frequency * (self.k1 + 1) / denominator
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [Scored(doc_id, score) for doc_id, score in ranked[:limit]]

    def explain(self, query: str, doc_id: str) -> list[tuple[str, float]]:
        """Per-term contribution for one document.

        The question "why did this passage come back?" has to be answerable
        without a debugger, both for tuning and for a user who thinks a result
        is wrong.
        """
        if doc_id not in self._lengths:
            return []
        average = self.average_length or 1.0
        length = self._lengths[doc_id]
        out: list[tuple[str, float]] = []
        for term in dict.fromkeys(tokenize(query)):
            frequency = next(
                (count for did, count in self._postings.get(term, ()) if did == doc_id), 0
            )
            if not frequency:
                continue
            denominator = frequency + self.k1 * (1 - self.b + self.b * length / average)
            out.append((term, self.idf(term) * frequency * (self.k1 + 1) / denominator))
        return sorted(out, key=lambda item: -item[1])


def rank_ids(results: Sequence[Scored]) -> list[str]:
    return [result.doc_id for result in results]

"""Combining two ranked lists.

Reciprocal rank fusion, from Cormack et al. (SIGIR 2009):

    RRF(d) = sum over rankers r of  weight_r / (k + rank_r(d))

The reason it is worth preferring over the obvious alternative, normalising both
score scales and adding them, is that the two rankers here do not produce
comparable numbers and never will. A cosine similarity lives in [-1, 1] and
clusters tightly near the top. A BM25 score is unbounded and depends on corpus
statistics. On Postgres the lexical side is ``ts_rank_cd`` instead, which is a
third scale again. Min-max normalising any of them makes the result depend on
how many candidates were retrieved, which is a knob nobody intends to be tuning.

RRF only reads *positions*, so it is immune to all of that. The cost is that it
discards magnitude: a passage that is a runaway best match scores the same as
one that barely edged out second place. ``k`` sets how quickly rank matters;
the conventional 60 means the difference between rank 1 and 2 is small and the
difference between 1 and 50 is large.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

DEFAULT_K = 60


@dataclass(frozen=True, slots=True)
class Fused:
    doc_id: str
    score: float
    #: Position in each contributing ranking, 1-based. Absent means the ranker
    #: did not return this document at all, which is worth surfacing: it is the
    #: difference between "both agreed" and "only one found it".
    ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    rankings: dict[str, Sequence[str]],
    *,
    k: int = DEFAULT_K,
    weights: dict[str, float] | None = None,
    limit: int | None = None,
) -> list[Fused]:
    """Fuse named rankings of document ids.

    Args:
        rankings: Ranker name to ordered ids, best first.
        k: Rank damping. Larger flattens the difference between positions.
        weights: Per-ranker multiplier, default 1.0 each.
        limit: Truncate the fused result.
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    weights = weights or {}
    scores: dict[str, float] = {}
    positions: dict[str, dict[str, int]] = {}

    for name, ordered in rankings.items():
        weight = weights.get(name, 1.0)
        for index, doc_id in enumerate(ordered, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + index)
            positions.setdefault(doc_id, {})[name] = index

    # Ties broken by id so the order is stable across runs. Retrieval that
    # reshuffles equal-scoring results between identical requests makes every
    # downstream comparison unreproducible.
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    fused = [Fused(doc_id, score, positions[doc_id]) for doc_id, score in ranked]
    return fused[:limit] if limit is not None else fused

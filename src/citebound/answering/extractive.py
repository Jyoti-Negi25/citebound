"""Answering without a language model.

Selects the sentences from the retrieved passages that best overlap the
question, and returns them verbatim with a citation each. Every word in the
output came from a document, so there is nothing to hallucinate.

Two reasons this is the default rather than a curiosity. It makes the whole
service runnable with no API key, which means the tests exercise the real answer
path instead of a mock. And it is the honest fallback when an LLM backend is
unavailable: quoting the three most relevant sentences is a worse answer than a
good synthesis, and a much better one than an outage.
"""

from __future__ import annotations

import re

from citebound.answering.base import Answer, Answerer, build_citations
from citebound.embeddings import tokenize
from citebound.errors import NoEvidence
from citebound.retrieval.service import Hit

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")

#: Words too common to count as evidence of overlap. Short on purpose: a longer
#: list starts removing words that carry meaning in a technical corpus, and IDF
#: in the retriever has already done the heavy lifting.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "about",
        "into",
        "if",
        "then",
        "than",
        "there",
        "their",
        "they",
        "we",
        "our",
        "us",
    ]
)


class ExtractiveAnswerer(Answerer):
    """Quotes the most relevant sentences, with a citation for each."""

    name = "extractive"

    def __init__(
        self, max_sentences: int = 3, max_passages: int = 3, min_overlap: float = 0.34
    ) -> None:
        if max_sentences < 1 or max_passages < 1:
            raise ValueError("max_sentences and max_passages must be at least 1")
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError("min_overlap must be between 0 and 1")
        self.max_sentences = max_sentences
        self.max_passages = max_passages
        #: Fraction of the question's meaningful terms a sentence must contain
        #: to be quoted. Without a floor, asking "how many days for a refund"
        #: returns the refund sentence *and* an unrelated shipping sentence that
        #: happens to contain the word "days". One wrong quote next to a right
        #: one is worse than the right one alone.
        self.min_overlap = min_overlap

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            raise NoEvidence("no passages were retrieved for this question")

        query_terms = {t for t in tokenize(question) if t not in STOPWORDS}
        selected: list[tuple[int, str, float]] = []

        for marker, hit in enumerate(hits[: self.max_passages], start=1):
            best = self._best_sentence(hit.passage.text, query_terms)
            if best is not None:
                selected.append((marker, best[0], best[1]))

        if not selected:
            # Retrieval returned something, but nothing in it shares a
            # meaningful word with the question. Saying so beats quoting the
            # first sentence of an unrelated passage.
            raise NoEvidence(
                "no retrieved passage contains enough of the question's terms",
                detail={"considered": len(hits), "min_overlap": self.min_overlap},
            )

        selected.sort(key=lambda item: -item[2])
        selected = selected[: self.max_sentences]
        selected.sort(key=lambda item: item[0])

        text = " ".join(f"{sentence.strip()} [{marker}]" for marker, sentence, _ in selected)
        return Answer(
            text=text,
            citations=build_citations(hits, [marker for marker, _, _ in selected]),
            backend=self.name,
        )

    def _best_sentence(self, passage: str, query_terms: set[str]) -> tuple[str, float] | None:
        """Highest-overlap sentence in ``passage``, or None if none overlap.

        Scored by the fraction of the question's meaningful terms present, with
        a mild penalty for length so a single rambling paragraph does not win by
        containing everything.
        """
        if not query_terms:
            return None
        best: tuple[str, float] | None = None
        for sentence in _SENTENCE.split(passage):
            cleaned = sentence.strip()
            if len(cleaned) < 20:
                continue
            terms = set(tokenize(cleaned))
            ratio = len(query_terms & terms) / len(query_terms)
            if ratio < self.min_overlap:
                continue
            score = ratio / (1.0 + len(terms) / 200.0)
            if best is None or score > best[1]:
                best = (cleaned, score)
        return best

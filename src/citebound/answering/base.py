"""What an answer is, and the rule every backend has to obey."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from citebound.retrieval.service import Hit

#: Markers the model is asked to emit, and which are parsed back out: [1], [2].
CITATION_MARKER = re.compile(r"\[(\d{1,2})\]")


@dataclass(frozen=True, slots=True)
class Citation:
    """A specific span of a specific document."""

    marker: int
    chunk_id: str
    document_id: str
    document_title: str
    heading: str
    page: int | None
    char_start: int
    char_end: int
    quote: str

    @property
    def locator(self) -> str:
        """A human-readable pointer, best available."""
        return format_locator(self.document_title, self.heading, self.page)


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    citations: list[Citation]
    backend: str
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def grounded(self) -> bool:
        return bool(self.citations)


class Answerer(ABC):
    """Produces an answer from retrieved passages.

    The contract is narrow and it is the point of the service: an answer must
    cite the passages it used, and a backend that cannot produce citations must
    raise rather than return ungrounded prose. Everything else is negotiable.
    """

    name: str = "answerer"
    model: str | None = None

    @abstractmethod
    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


def format_locator(title: str, heading: str, page: int | None) -> str:
    """``Handbook > Refunds > Eligibility (p. 4)``, without repeating the title.

    A document whose first heading is its own name is the normal case for
    Markdown, so the heading path usually starts with the title. Printing it
    twice makes every citation look broken.
    """
    parts = [title] if title else []
    components = [part for part in heading.split(" > ") if part]
    if components and title and components[0].strip().lower() == title.strip().lower():
        components = components[1:]
    parts.extend(components)
    locator = " > ".join(parts)
    return f"{locator} (p. {page})" if page is not None else locator


def build_citations(hits: list[Hit], markers: list[int], quote_chars: int = 320) -> list[Citation]:
    """Resolve 1-based markers back to the passages they refer to.

    Out-of-range markers are dropped rather than clamped. A model that cites [7]
    when six passages were supplied has not made an off-by-one error worth
    guessing at; silently pointing that citation at passage 6 would attach a
    real document to a claim nothing supports.
    """
    citations: list[Citation] = []
    seen: set[int] = set()
    for marker in markers:
        if marker in seen or not 1 <= marker <= len(hits):
            continue
        seen.add(marker)
        hit = hits[marker - 1]
        passage = hit.passage
        quote = passage.text.strip()
        if len(quote) > quote_chars:
            quote = quote[:quote_chars].rsplit(" ", 1)[0] + "..."
        citations.append(
            Citation(
                marker=marker,
                chunk_id=passage.chunk_id,
                document_id=passage.document_id,
                document_title=passage.document_title,
                heading=passage.heading_path,
                page=passage.page,
                char_start=passage.char_start,
                char_end=passage.char_end,
                quote=quote,
            )
        )
    return citations


def format_passages(hits: list[Hit]) -> str:
    """Number the passages for the prompt, with their locators."""
    blocks = []
    for index, hit in enumerate(hits, start=1):
        passage = hit.passage
        locator = format_locator(passage.document_title, passage.heading_path, passage.page)
        blocks.append(f"[{index}] {locator}\n{passage.text.strip()}")
    return "\n\n".join(blocks)

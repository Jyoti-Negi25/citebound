"""What an extractor produces.

Extraction returns *blocks*, not a wall of text. A block is a paragraph, a list
item, a table row or a code fence, tagged with the headings above it and the
page it came from. Chunking then works on blocks, which is what lets a chunk
stop at a heading boundary instead of in the middle of a sentence, and what lets
a citation say "Billing > Refunds, page 4" instead of "chunk 47".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

BLOCK_SEPARATOR = "\n\n"


@dataclass(frozen=True, slots=True)
class Block:
    """One coherent run of text, with where it came from."""

    text: str
    heading_path: tuple[str, ...] = ()
    page: int | None = None

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)


@dataclass(frozen=True, slots=True)
class Placed:
    """A block plus its span in the reconstructed plain text."""

    block: Block
    start: int
    end: int


@dataclass(slots=True)
class Extracted:
    """The result of reading a file."""

    title: str
    blocks: list[Block]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """The blocks joined back into plain text.

        Offsets recorded on chunks index into *this* string, so a citation can
        be resolved to an exact span. That only holds because the join is
        deterministic and :meth:`placed` uses the same separator.
        """
        return BLOCK_SEPARATOR.join(block.text for block in self.blocks)

    def placed(self) -> list[Placed]:
        """Every block with its character span in :attr:`text`."""
        out: list[Placed] = []
        cursor = 0
        for index, block in enumerate(self.blocks):
            if index:
                cursor += len(BLOCK_SEPARATOR)
            out.append(Placed(block, cursor, cursor + len(block.text)))
            cursor += len(block.text)
        return out

    @property
    def n_pages(self) -> int:
        pages = {b.page for b in self.blocks if b.page is not None}
        return len(pages)


class Extractor(Protocol):
    """Turns raw bytes into blocks."""

    #: Media types this extractor claims.
    content_types: tuple[str, ...]
    #: Filename suffixes, used when the client sends a useless content type.
    #: Consulted first: browsers send application/octet-stream for anything they
    #: do not recognise, so the suffix is often the only usable signal.
    suffixes: tuple[str, ...]

    def extract(self, data: bytes, *, filename: str) -> Extracted: ...


def clean(text: str) -> str:
    """Collapse runs of whitespace without destroying paragraph structure."""
    return " ".join(text.split())


def paragraphs(text: str) -> list[str]:
    """Split on blank lines, dropping empties."""
    parts = [clean(part) for part in text.split("\n\n")]
    return [part for part in parts if part]

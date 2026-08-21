"""File format handling.

Dispatch is by content type first and by filename suffix second. Both are
needed: browsers send ``application/octet-stream`` for anything they do not
recognise, and command line clients often send nothing useful at all, so the
suffix is frequently the only signal available.
"""

from __future__ import annotations

from citebound.errors import UnsupportedMediaType
from citebound.extract.base import Block, Extracted, Extractor, Placed
from citebound.extract.docx import DocxExtractor
from citebound.extract.html import HtmlExtractor
from citebound.extract.pdf import PdfExtractor
from citebound.extract.plaintext import MarkdownExtractor, PlainTextExtractor

__all__ = [
    "Block",
    "DocxExtractor",
    "Extracted",
    "Extractor",
    "HtmlExtractor",
    "MarkdownExtractor",
    "PdfExtractor",
    "Placed",
    "PlainTextExtractor",
    "extract",
    "supported_suffixes",
    "supported_types",
]

EXTRACTORS: tuple[Extractor, ...] = (
    MarkdownExtractor(),
    PdfExtractor(),
    DocxExtractor(),
    HtmlExtractor(),
    PlainTextExtractor(),
)

_VAGUE_TYPES = {"", "application/octet-stream", "binary/octet-stream", "application/x-download"}


def supported_types() -> list[str]:
    return sorted({t for extractor in EXTRACTORS for t in extractor.content_types})


def supported_suffixes() -> list[str]:
    return sorted({s for extractor in EXTRACTORS for s in extractor.suffixes})


def find_extractor(content_type: str, filename: str) -> Extractor:
    """Pick an extractor, preferring the declared type but trusting the suffix.

    A client that says ``text/plain`` for a ``.md`` file gets the Markdown
    reader anyway: the suffix is the more specific claim, and treating Markdown
    as plain text silently discards the heading structure that citations depend
    on. It is not a security decision, so preferring the more useful signal
    costs nothing.
    """
    normalised = (content_type or "").split(";")[0].strip().lower()
    lower = filename.lower()

    by_suffix = next((e for e in EXTRACTORS if any(lower.endswith(s) for s in e.suffixes)), None)
    if by_suffix is not None:
        return by_suffix
    if normalised not in _VAGUE_TYPES:
        by_type = next((e for e in EXTRACTORS if normalised in e.content_types), None)
        if by_type is not None:
            return by_type
    if normalised.startswith("text/"):
        return PlainTextExtractor()

    raise UnsupportedMediaType(
        f"cannot read {filename!r} ({content_type or 'no content type'})",
        detail={"supported_types": supported_types(), "supported_suffixes": supported_suffixes()},
    )


def extract(data: bytes, *, filename: str, content_type: str = "") -> Extracted:
    return find_extractor(content_type, filename).extract(data, filename=filename)

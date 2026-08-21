"""PDF, one page at a time.

Deliberately does not guess at headings. A PDF has no heading structure, only
glyphs at positions, and inferring it from font size is unreliable enough that a
wrong ``heading_path`` on a citation is worse than an empty one. Page numbers
are real, so those are recorded and used in citations instead.
"""

from __future__ import annotations

from typing import Any

from citebound.errors import DependencyMissing, ExtractionFailed
from citebound.extract.base import Block, Extracted, paragraphs
from citebound.extract.plaintext import _title_from


def _pypdf() -> Any:
    try:
        import pypdf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DependencyMissing("PDF extraction", "pypdf", "documents") from exc
    return pypdf


class PdfExtractor:
    content_types: tuple[str, ...] = ("application/pdf",)
    suffixes: tuple[str, ...] = (".pdf",)

    def extract(self, data: bytes, *, filename: str) -> Extracted:
        import io

        pypdf = _pypdf()
        try:
            reader = pypdf.PdfReader(io.BytesIO(data))
        except Exception as exc:
            raise ExtractionFailed(f"could not open {filename} as a PDF: {exc}") from exc

        if getattr(reader, "is_encrypted", False):
            # An empty-password decrypt covers the common "owner password only"
            # case; anything else needs a password we do not have.
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ExtractionFailed(f"{filename} is encrypted") from exc

        blocks: list[Block] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                # One unreadable page should not lose the other three hundred.
                continue
            blocks.extend(Block(text=part, page=number) for part in paragraphs(text))

        if not blocks:
            raise ExtractionFailed(
                f"no text found in {filename}; a scanned PDF needs OCR first, "
                "which this service does not do"
            )

        metadata = _document_info(reader)
        return Extracted(
            title=metadata.get("title") or _title_from(filename),
            blocks=blocks,
            metadata={**metadata, "pages": len(reader.pages)},
        )


def _document_info(reader: Any) -> dict[str, str]:
    try:
        info = reader.metadata or {}
    except Exception:  # pragma: no cover - malformed metadata dictionaries
        return {}
    out: dict[str, str] = {}
    for key, name in (("/Title", "title"), ("/Author", "author"), ("/Subject", "subject")):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            out[name] = value.strip()
    return out

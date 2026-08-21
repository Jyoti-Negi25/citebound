"""Word documents.

Unlike a PDF, a .docx really does carry structure: paragraph styles name the
heading levels. So the heading path here is read rather than guessed, and tables
are flattened row by row so their contents stay searchable.
"""

from __future__ import annotations

import io
from typing import Any

from citebound.errors import DependencyMissing, ExtractionFailed
from citebound.extract.base import Block, Extracted, clean
from citebound.extract.plaintext import _title_from


def _docx() -> Any:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DependencyMissing("DOCX extraction", "python-docx", "documents") from exc
    return docx


def _heading_level(style_name: str) -> int | None:
    """``Heading 2`` -> 2, ``Title`` -> 1, anything else -> None."""
    name = (style_name or "").strip()
    if name.lower() == "title":
        return 1
    if not name.lower().startswith("heading"):
        return None
    tail = name[len("heading") :].strip()
    return int(tail) if tail.isdigit() else None


class DocxExtractor:
    content_types: tuple[str, ...] = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    suffixes: tuple[str, ...] = (".docx",)

    def extract(self, data: bytes, *, filename: str) -> Extracted:
        docx = _docx()
        try:
            document = docx.Document(io.BytesIO(data))
        except Exception as exc:
            raise ExtractionFailed(f"could not open {filename} as a .docx: {exc}") from exc

        blocks: list[Block] = []
        stack: list[tuple[int, str]] = []
        title = ""

        for paragraph in document.paragraphs:
            text = clean(paragraph.text)
            if not text:
                continue
            level = _heading_level(getattr(paragraph.style, "name", ""))
            if level is not None:
                if level == 1 and not title:
                    title = text
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
                continue
            blocks.append(Block(text=text, heading_path=tuple(t for _, t in stack)))

        for table in document.tables:
            for row in table.rows:
                cells = [clean(cell.text) for cell in row.cells]
                line = " | ".join(cell for cell in cells if cell)
                if line:
                    blocks.append(Block(text=line, heading_path=tuple(t for _, t in stack)))

        if not blocks:
            raise ExtractionFailed(f"{filename} contains no readable text")

        core = getattr(document, "core_properties", None)
        metadata = {}
        for attribute in ("author", "subject"):
            value = getattr(core, attribute, None)
            if isinstance(value, str) and value.strip():
                metadata[attribute] = value.strip()
        core_title = getattr(core, "title", None)
        return Extracted(
            title=title or (core_title or "").strip() or _title_from(filename),
            blocks=blocks,
            metadata=metadata,
        )

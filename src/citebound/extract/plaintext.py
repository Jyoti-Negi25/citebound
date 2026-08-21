"""Plain text and Markdown."""

from __future__ import annotations

import re

from citebound.errors import ExtractionFailed
from citebound.extract.base import Block, Extracted, clean, paragraphs

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*```")
_SETEXT_H1 = re.compile(r"^=+\s*$")
_SETEXT_H2 = re.compile(r"^-{2,}\s*$")


def decode(data: bytes) -> str:
    """UTF-8, then Latin-1 as a last resort.

    Latin-1 cannot fail, so this never raises on encoding. It can produce
    mojibake, which is preferable to refusing a document because someone's
    export tool emitted CP-1252.
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


class PlainTextExtractor:
    content_types: tuple[str, ...] = ("text/plain",)
    suffixes: tuple[str, ...] = (".txt", ".text", ".log")

    def extract(self, data: bytes, *, filename: str) -> Extracted:
        text = decode(data)
        blocks = [Block(text=part) for part in paragraphs(text)]
        if not blocks:
            raise ExtractionFailed(f"{filename} contains no readable text")
        return Extracted(title=_title_from(filename), blocks=blocks)


class MarkdownExtractor:
    """Markdown, with the heading hierarchy preserved.

    Both heading styles are recognised: ``## Refunds`` and the underlined form.
    Code fences are kept verbatim as single blocks, because collapsing the
    whitespace inside one, which is what the paragraph path does, destroys the
    indentation that made the code readable.
    """

    content_types: tuple[str, ...] = ("text/markdown", "text/x-markdown")
    suffixes: tuple[str, ...] = (".md", ".markdown", ".mdown")

    def extract(self, data: bytes, *, filename: str) -> Extracted:
        lines = decode(data).splitlines()
        lines, metadata = _strip_front_matter(lines)

        blocks: list[Block] = []
        stack: list[tuple[int, str]] = []
        buffer: list[str] = []
        title = ""

        def flush() -> None:
            nonlocal buffer
            for part in paragraphs("\n".join(buffer)):
                blocks.append(Block(text=part, heading_path=_path(stack)))
            buffer = []

        def push(level: int, text: str) -> None:
            nonlocal title
            flush()
            if level == 1 and not title:
                title = text
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))

        index = 0
        while index < len(lines):
            line = lines[index]

            if _FENCE.match(line):
                flush()
                fence = [line]
                index += 1
                while index < len(lines):
                    fence.append(lines[index])
                    closed = bool(_FENCE.match(lines[index]))
                    index += 1
                    if closed:
                        break
                blocks.append(Block(text="\n".join(fence), heading_path=_path(stack)))
                continue

            atx = _HEADING.match(line)
            if atx:
                push(len(atx.group(1)), clean(atx.group(2)))
                index += 1
                continue

            underline = _setext_level(lines, index)
            if underline:
                push(underline, clean(line))
                index += 2  # skip the underline itself
                continue

            buffer.append(line)
            index += 1

        flush()
        if not blocks:
            raise ExtractionFailed(f"{filename} contains no readable text")
        return Extracted(
            title=title or metadata.get("title") or _title_from(filename),
            blocks=blocks,
            metadata=metadata,
        )


def _setext_level(lines: list[str], index: int) -> int:
    """1 or 2 if ``lines[index]`` is an underlined heading, else 0."""
    text = lines[index]
    if not text.strip() or index + 1 >= len(lines):
        return 0
    if _HEADING.match(text) or _FENCE.match(text):
        return 0
    following = lines[index + 1]
    if _SETEXT_H1.match(following):
        return 1
    # A run of dashes under a *list item* is a horizontal rule, not a heading.
    if _SETEXT_H2.match(following) and not text.lstrip().startswith(("-", "*", "+")):
        return 2
    return 0


def _strip_front_matter(lines: list[str]) -> tuple[list[str], dict[str, str]]:
    """Remove a leading YAML block, keeping simple ``key: value`` pairs.

    Parsed by hand rather than with a YAML library: the front matter of a
    document is untrusted input, and this needs nothing beyond flat strings.
    """
    if not lines or lines[0].strip() != "---":
        return lines, {}
    for end, line in enumerate(lines[1:], start=1):
        if line.strip() in {"---", "..."}:
            metadata: dict[str, str] = {}
            for entry in lines[1:end]:
                key, separator, value = entry.partition(":")
                if separator and key.strip():
                    metadata[key.strip()] = value.strip().strip("\"'")
            return lines[end + 1 :], metadata
    return lines, {}  # unterminated: treat it as ordinary content


def _path(stack: list[tuple[int, str]]) -> tuple[str, ...]:
    return tuple(text for _, text in stack)


def _title_from(filename: str) -> str:
    stem = filename.rsplit("/", 1)[-1]
    for suffix in (".txt", ".text", ".log", ".md", ".markdown", ".mdown", ".pdf", ".docx", ".html"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem.replace("_", " ").replace("-", " ").strip() or "Untitled"

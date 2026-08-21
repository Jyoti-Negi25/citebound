"""HTML, using the standard library parser.

No BeautifulSoup. ``html.parser`` handles everything needed here (headings,
block boundaries, entity decoding) and the dependency is not worth carrying for
a service whose HTML input is usually an exported document rather than a page
scraped off the open web.
"""

from __future__ import annotations

from html.parser import HTMLParser

from citebound.errors import ExtractionFailed
from citebound.extract.base import Block, Extracted, clean
from citebound.extract.plaintext import _title_from, decode

_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_BLOCK_TAGS = {
    "p",
    "li",
    "td",
    "th",
    "pre",
    "blockquote",
    "dd",
    "dt",
    "figcaption",
    "caption",
}
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg"}


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.title = ""
        self._stack: list[tuple[int, str]] = []
        self._buffer: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self._heading_level: int | None = None

    # ------------------------------------------------------------- handlers

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in _HEADINGS:
            self._flush()
            self._heading_level = _HEADINGS[tag]
            return
        if tag in _BLOCK_TAGS or tag in {"div", "section", "article", "br"}:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth = max(self._skip_depth - 1, 0)
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
            return
        if tag in _HEADINGS and self._heading_level is not None:
            self._push_heading(self._heading_level, clean("".join(self._buffer)))
            self._buffer = []
            self._heading_level = None
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title = clean(self.title + data)
            return
        self._buffer.append(data)

    def close(self) -> None:
        super().close()
        if self._heading_level is not None:
            self._push_heading(self._heading_level, clean("".join(self._buffer)))
            self._buffer = []
        self._flush()

    # -------------------------------------------------------------- helpers

    def _flush(self) -> None:
        text = clean("".join(self._buffer))
        self._buffer = []
        if text:
            self.blocks.append(Block(text=text, heading_path=self._path()))

    def _push_heading(self, level: int, text: str) -> None:
        if not text:
            return
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, text))

    def _path(self) -> tuple[str, ...]:
        return tuple(text for _, text in self._stack)


class HtmlExtractor:
    content_types: tuple[str, ...] = ("text/html", "application/xhtml+xml")
    suffixes: tuple[str, ...] = (".html", ".htm", ".xhtml")

    def extract(self, data: bytes, *, filename: str) -> Extracted:
        collector = _Collector()
        try:
            collector.feed(decode(data))
            collector.close()
        except Exception as exc:  # pragma: no cover - html.parser is forgiving
            raise ExtractionFailed(f"could not parse {filename}: {exc}") from exc

        if not collector.blocks:
            raise ExtractionFailed(f"{filename} contains no readable text")
        return Extracted(title=collector.title or _title_from(filename), blocks=collector.blocks)

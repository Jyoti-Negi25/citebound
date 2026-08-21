"""Turning blocks into retrievable chunks.

Three rules, in priority order:

1. **A chunk is a contiguous character span of the extracted text.** Not a
   reassembled paraphrase. Every chunk satisfies
   ``chunk.text == extracted.text[chunk.char_start:chunk.char_end]``, which is
   what makes a citation resolvable back to the original rather than merely
   plausible. There is a test that asserts it for every chunk of every fixture.
2. **Prefer to break where the document breaks.** A heading change is a real
   topic boundary and is worth ending a chunk on, unless the chunk so far is too
   small to stand alone. A change of *top-level* heading always breaks, however
   small the chunk: merging the end of "Refunds" into the start of "Shipping"
   produces a passage that cannot be honestly labelled as either.

   When a chunk does span sibling sections, its ``heading_path`` is the longest
   common prefix of what it contains, not the heading of its first line. A chunk
   holding "Refunds > Eligibility" and "Refunds > Processing time" is cited as
   "Refunds". Labelling it "Refunds > Eligibility" would attach a precise,
   wrong locator to half its text, and a citation that is confidently wrong is
   worse than one that is vague.
3. **Overlap only within a heading.** Carrying the tail of the previous chunk
   forward helps when an answer straddles a boundary, but carrying it *across* a
   heading pulls unrelated text into a passage that may then get cited for a
   claim it does not support. So the overlap stops at the boundary.

On token counts: these are estimated, not tokenised. Counting exactly would mean
depending on a specific model's tokeniser, and the count is used for budgeting
rather than for billing. The estimator is calibrated to run slightly high on
English prose, so a chunk budgeted at 320 tokens does not arrive at 400.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from citebound.extract.base import Extracted, Placed

_WORD = re.compile(r"\w+|[^\w\s]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")

#: Words per token for English prose. Real tokenisers land near 0.75; rounding
#: down here makes the estimate conservative, which is the safe direction when
#: the number is a budget.
_TOKENS_PER_WORD = 1.35


def count_tokens(text: str) -> int:
    """Estimate the token count of ``text``.

    Words and standalone punctuation are counted separately, because a line of
    JSON or a table row is mostly punctuation and a word count badly
    underestimates it.
    """
    if not text:
        return 0
    pieces = _WORD.findall(text)
    words = sum(1 for piece in pieces if piece.isalnum())
    symbols = len(pieces) - words
    return max(1, int(words * _TOKENS_PER_WORD) + symbols)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable passage and its exact provenance."""

    text: str
    heading_path: tuple[str, ...]
    char_start: int
    char_end: int
    page: int | None
    token_count: int

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)


@dataclass(frozen=True, slots=True)
class _Unit:
    """The smallest thing a chunk boundary may fall between."""

    start: int
    end: int
    heading_path: tuple[str, ...]
    page: int | None
    tokens: int


def chunk_document(
    extracted: Extracted,
    *,
    target_tokens: int = 320,
    overlap_tokens: int = 64,
    min_tokens: int = 48,
) -> list[Chunk]:
    """Split ``extracted`` into chunks of roughly ``target_tokens``."""
    if target_tokens < 1:
        raise ValueError("target_tokens must be positive")
    if overlap_tokens >= target_tokens:
        # Equal or larger overlap means the window never advances.
        raise ValueError("overlap_tokens must be smaller than target_tokens")
    if min_tokens < 0:
        raise ValueError("min_tokens must not be negative")

    text = extracted.text
    units = _to_units(extracted.placed(), text, target_tokens)
    if not units:
        return []

    chunks: list[Chunk] = []
    current: list[_Unit] = []
    size = 0

    for unit in units:
        previous = current[-1] if current else None
        boundary = previous is not None and (
            size + unit.tokens > target_tokens
            or _top_level(unit.heading_path) != _top_level(previous.heading_path)
            or (unit.heading_path != previous.heading_path and size >= min_tokens)
        )
        if boundary:
            chunks.append(_build(current, text))
            current = _overlap_from(current, unit, overlap_tokens)
            size = sum(u.tokens for u in current)
        current.append(unit)
        size += unit.tokens

    if current:
        chunks.append(_build(current, text))
    return chunks


def _to_units(placed: list[Placed], text: str, target_tokens: int) -> list[_Unit]:
    """One unit per block, except blocks too large to fit a chunk on their own."""
    units: list[_Unit] = []
    for item in placed:
        tokens = count_tokens(item.block.text)
        if tokens <= target_tokens:
            if item.block.text.strip():
                units.append(
                    _Unit(item.start, item.end, item.block.heading_path, item.block.page, tokens)
                )
            continue
        units.extend(_split_oversized(item, text, target_tokens))
    return units


def _split_oversized(item: Placed, text: str, target_tokens: int) -> list[_Unit]:
    """Break a long block on sentence boundaries, falling back to a hard cut.

    A single sentence longer than the whole budget does happen: a minified line,
    a table serialised into one paragraph, a legal clause with no full stop for
    two hundred words. Refusing to split it would put an oversized chunk into
    the index, so it gets cut on a word boundary instead.
    """
    body = text[item.start : item.end]
    units: list[_Unit] = []
    cursor = item.start
    for sentence in _SENTENCE_END.split(body):
        if not sentence:
            continue
        offset = text.find(sentence, cursor, item.end)
        if offset < 0:  # pragma: no cover - split() output always occurs in body
            continue
        end = offset + len(sentence)
        tokens = count_tokens(sentence)
        if tokens <= target_tokens:
            units.append(_Unit(offset, end, item.block.heading_path, item.block.page, tokens))
        else:
            units.extend(_hard_cut(text, offset, end, item, target_tokens))
        cursor = end
    return units


def _hard_cut(text: str, start: int, end: int, item: Placed, target_tokens: int) -> list[_Unit]:
    """Cut ``text[start:end]`` into pieces on whitespace, never mid-word."""
    units: list[_Unit] = []
    cursor = start
    approx_chars = max(target_tokens * 3, 200)
    while cursor < end:
        stop = min(cursor + approx_chars, end)
        if stop < end:
            space = text.rfind(" ", cursor + 1, stop)
            if space > cursor:
                stop = space
        piece = text[cursor:stop]
        if piece.strip():
            units.append(
                _Unit(cursor, stop, item.block.heading_path, item.block.page, count_tokens(piece))
            )
        cursor = stop if stop > cursor else end
    return units


def _overlap_from(previous: list[_Unit], upcoming: _Unit, overlap_tokens: int) -> list[_Unit]:
    """Trailing units of ``previous`` to repeat, stopping at a heading change."""
    if overlap_tokens <= 0:
        return []
    carried: list[_Unit] = []
    budget = 0
    for unit in reversed(previous):
        if unit.heading_path != upcoming.heading_path:
            break
        if budget + unit.tokens > overlap_tokens:
            break
        carried.insert(0, unit)
        budget += unit.tokens
    return carried


def _top_level(heading_path: tuple[str, ...]) -> str:
    return heading_path[0] if heading_path else ""


def _common_prefix(paths: list[tuple[str, ...]]) -> tuple[str, ...]:
    """The deepest heading path all of ``paths`` sit under."""
    if not paths:
        return ()
    prefix = paths[0]
    for path in paths[1:]:
        limit = min(len(prefix), len(path))
        cut = limit
        for index in range(limit):
            if prefix[index] != path[index]:
                cut = index
                break
        prefix = prefix[:cut]
        if not prefix:
            break
    return prefix


def _build(units: list[_Unit], text: str) -> Chunk:
    start = units[0].start
    end = units[-1].end
    body = text[start:end]
    pages = [u.page for u in units if u.page is not None]
    return Chunk(
        text=body,
        heading_path=_common_prefix([u.heading_path for u in units]),
        char_start=start,
        char_end=end,
        # The first page a chunk touches: a citation should point at where the
        # passage begins, not where it happens to spill over.
        page=pages[0] if pages else None,
        token_count=count_tokens(body),
    )

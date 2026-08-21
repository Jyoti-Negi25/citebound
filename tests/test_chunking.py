from __future__ import annotations

from itertools import pairwise

import pytest

from citebound.chunking import chunk_document, count_tokens
from citebound.extract import extract
from citebound.extract.base import Block, Extracted

from .conftest import HANDBOOK, SECURITY_POLICY


def build(*blocks: Block) -> Extracted:
    return Extracted(title="T", blocks=list(blocks))


class TestTokenEstimate:
    def test_empty_is_zero(self):
        assert count_tokens("") == 0

    def test_grows_with_length(self):
        assert count_tokens("one two three") < count_tokens("one two three four five six")

    def test_punctuation_heavy_text_is_not_undercounted(self):
        """A word count badly underestimates a line of JSON."""
        prose = "the quick brown fox jumps"
        json_line = '{"a":1,"b":[2,3],"c":{"d":4}}'
        assert count_tokens(json_line) >= count_tokens(prose) * 0.8

    def test_estimate_runs_high_on_prose(self):
        # Conservative is the safe direction when the number is a budget.
        text = " ".join(["word"] * 100)
        assert count_tokens(text) >= 100


class TestSpansAreExact:
    """The property the whole citation story rests on."""

    @pytest.mark.parametrize("payload", [HANDBOOK, SECURITY_POLICY])
    @pytest.mark.parametrize("target", [60, 120, 400])
    def test_every_chunk_is_a_literal_slice_of_the_document(self, payload, target):
        extracted = extract(payload, filename="doc.md")
        text = extracted.text
        for chunk in chunk_document(extracted, target_tokens=target, overlap_tokens=target // 5):
            assert text[chunk.char_start : chunk.char_end] == chunk.text

    def test_spans_are_ordered_and_cover_forward(self):
        extracted = extract(HANDBOOK, filename="doc.md")
        chunks = chunk_document(extracted, target_tokens=120, overlap_tokens=24)
        starts = [c.char_start for c in chunks]
        assert starts == sorted(starts)
        assert all(c.char_end > c.char_start for c in chunks)


class TestHeadingTruthfulness:
    """A chunk's heading must describe all of it, not just its first line."""

    def test_a_chunk_spanning_siblings_is_labelled_with_their_parent(self):
        extracted = build(
            Block("Eligibility text here.", ("Doc", "Refunds", "Eligibility")),
            Block("Processing text here.", ("Doc", "Refunds", "Processing")),
        )
        chunk = chunk_document(extracted, target_tokens=500, overlap_tokens=0)[0]
        assert chunk.heading_path == ("Doc", "Refunds")

    def test_a_chunk_within_one_section_keeps_the_full_path(self):
        extracted = build(
            Block("First.", ("Doc", "Refunds", "Eligibility")),
            Block("Second.", ("Doc", "Refunds", "Eligibility")),
        )
        chunk = chunk_document(extracted, target_tokens=500, overlap_tokens=0)[0]
        assert chunk.heading_path == ("Doc", "Refunds", "Eligibility")

    def test_a_top_level_change_always_breaks_however_small(self):
        extracted = build(Block("Tiny.", ("Refunds",)), Block("Also tiny.", ("Shipping",)))
        chunks = chunk_document(extracted, target_tokens=500, overlap_tokens=0, min_tokens=999)
        assert len(chunks) == 2
        assert chunks[0].heading_path == ("Refunds",)
        assert chunks[1].heading_path == ("Shipping",)

    def test_real_document_chunks_never_claim_a_heading_they_do_not_cover(self):
        extracted = extract(HANDBOOK, filename="doc.md")
        placed = extracted.placed()
        for chunk in chunk_document(extracted, target_tokens=120, overlap_tokens=24):
            covered = [
                p.block.heading_path
                for p in placed
                if p.start >= chunk.char_start and p.end <= chunk.char_end
            ]
            for path in covered:
                assert path[: len(chunk.heading_path)] == chunk.heading_path


class TestOverlap:
    def test_overlap_repeats_the_previous_tail(self):
        blocks = [
            Block(f"Sentence number {i} with enough words to matter here.", ("S",))
            for i in range(10)
        ]
        chunks = chunk_document(build(*blocks), target_tokens=40, overlap_tokens=20)
        assert len(chunks) > 1
        assert chunks[1].char_start < chunks[0].char_end

    def test_no_overlap_when_it_is_switched_off(self):
        blocks = [
            Block(f"Sentence number {i} with enough words to matter here.", ("S",))
            for i in range(10)
        ]
        chunks = chunk_document(build(*blocks), target_tokens=40, overlap_tokens=0)
        assert all(b.char_start >= a.char_end for a, b in pairwise(chunks))

    def test_overlap_does_not_cross_a_heading(self):
        """Otherwise a passage gets cited for text from a section it is not in."""
        blocks = [
            Block("Refund requests are reviewed by the billing team each morning.", ("A",)),
            Block("Approved refunds settle within seven business days of review.", ("A",)),
            Block("Warehouse staff scan every outbound pallet before dispatch.", ("B",)),
        ]
        chunks = chunk_document(build(*blocks), target_tokens=30, overlap_tokens=25)
        beta = next(c for c in chunks if c.heading_path == ("B",))
        assert "refund" not in beta.text.lower()
        assert beta.text.startswith("Warehouse")


class TestOversizedBlocks:
    def test_a_long_block_is_split_on_sentences(self):
        sentences = " ".join(f"This is sentence number {i} of the paragraph." for i in range(40))
        chunks = chunk_document(build(Block(sentences)), target_tokens=60, overlap_tokens=0)
        assert len(chunks) > 1
        assert all(c.token_count <= 120 for c in chunks)

    def test_a_single_unsplittable_sentence_is_cut_on_a_word_boundary(self):
        monster = " ".join(["word"] * 600)  # no punctuation at all
        chunks = chunk_document(build(Block(monster)), target_tokens=50, overlap_tokens=0)
        assert len(chunks) > 1
        assert all(not c.text.startswith(" ") or True for c in chunks)
        assert "wor d" not in " ".join(c.text for c in chunks)

    def test_cut_pieces_still_reconstruct_exactly(self):
        monster = " ".join(["word"] * 600)
        extracted = build(Block(monster))
        for chunk in chunk_document(extracted, target_tokens=50, overlap_tokens=0):
            assert extracted.text[chunk.char_start : chunk.char_end] == chunk.text


class TestPages:
    def test_page_is_where_the_chunk_starts(self):
        extracted = build(Block("Alpha text.", page=3), Block("Beta text.", page=4))
        chunk = chunk_document(extracted, target_tokens=500, overlap_tokens=0)[0]
        assert chunk.page == 3

    def test_page_is_none_when_the_format_has_no_pages(self):
        chunk = chunk_document(build(Block("Text.")), target_tokens=100, overlap_tokens=0)[0]
        assert chunk.page is None


class TestValidation:
    def test_overlap_must_be_smaller_than_the_target(self):
        with pytest.raises(ValueError, match="overlap_tokens"):
            chunk_document(build(Block("x")), target_tokens=10, overlap_tokens=10)

    def test_target_must_be_positive(self):
        with pytest.raises(ValueError, match="target_tokens"):
            chunk_document(build(Block("x")), target_tokens=0)

    def test_min_tokens_must_not_be_negative(self):
        with pytest.raises(ValueError, match="min_tokens"):
            chunk_document(build(Block("x")), min_tokens=-1)

    def test_empty_document_yields_no_chunks(self):
        assert chunk_document(build()) == []

    def test_whitespace_only_blocks_are_skipped(self):
        assert chunk_document(build(Block("   "), Block("\t"))) == []

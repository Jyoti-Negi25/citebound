from __future__ import annotations

from types import SimpleNamespace

import pytest

from citebound.answering.base import Citation, build_citations, format_locator, format_passages
from citebound.answering.extractive import ExtractiveAnswerer
from citebound.answering.llm import (
    INSUFFICIENT,
    AnthropicAnswerer,
    OpenAIAnswerer,
    build_prompt,
    parse_markers,
    validate,
)
from citebound.errors import NoEvidence
from citebound.retrieval.service import Hit
from citebound.store.base import Passage


def hit(text: str, *, title="Handbook", heading="Refunds", page=None, chunk_id="c1") -> Hit:
    return Hit(
        passage=Passage(
            chunk_id=chunk_id,
            document_id="d1",
            document_title=title,
            ordinal=0,
            text=text,
            heading_path=heading,
            page=page,
            char_start=0,
            char_end=len(text),
        ),
        score=0.5,
        ranks={"vector": 1},
    )


REFUND = hit("Customers may request a refund within 30 days of purchase. Final sale items differ.")
SHIPPING = hit(
    "Standard shipping arrives in three to five business days.",
    heading="Shipping",
    chunk_id="c2",
)


class TestLocator:
    def test_full_path(self):
        assert format_locator("Handbook", "Refunds > Eligibility", 4) == (
            "Handbook > Refunds > Eligibility (p. 4)"
        )

    def test_title_is_not_repeated_when_it_is_also_the_first_heading(self):
        """Markdown documents whose H1 is their title are the normal case."""
        assert format_locator("Handbook", "Handbook > Refunds", None) == "Handbook > Refunds"

    def test_case_insensitive_match(self):
        assert format_locator("Handbook", "handbook > Refunds", None) == "Handbook > Refunds"

    def test_no_heading(self):
        assert format_locator("Handbook", "", None) == "Handbook"

    def test_page_only(self):
        assert format_locator("Scan", "", 12) == "Scan (p. 12)"


class TestBuildCitations:
    def test_markers_resolve_to_passages(self):
        citations = build_citations([REFUND, SHIPPING], [2])
        assert citations[0].chunk_id == "c2"
        assert citations[0].marker == 2

    def test_out_of_range_markers_are_dropped_not_clamped(self):
        """Pointing [7] at passage 2 would attach a real source to nothing."""
        assert build_citations([REFUND, SHIPPING], [7]) == []

    def test_zero_and_negative_markers_are_dropped(self):
        assert build_citations([REFUND], [0]) == []

    def test_duplicates_collapse(self):
        assert len(build_citations([REFUND], [1, 1, 1])) == 1

    def test_order_follows_the_markers(self):
        citations = build_citations([REFUND, SHIPPING], [2, 1])
        assert [c.marker for c in citations] == [2, 1]

    def test_long_quotes_are_truncated_on_a_word_boundary(self):
        long_hit = hit("word " * 500)
        quote = build_citations([long_hit], [1], quote_chars=100)[0].quote
        assert quote.endswith("...")
        assert len(quote) <= 104

    def test_the_quote_comes_from_the_passage_not_the_model(self):
        assert build_citations([REFUND], [1])[0].quote.startswith("Customers may request")

    def test_offsets_are_carried_through(self):
        citation = build_citations([REFUND], [1])[0]
        assert citation.char_start == 0
        assert citation.char_end == len(REFUND.passage.text)


class TestFormatPassages:
    def test_passages_are_numbered_from_one(self):
        rendered = format_passages([REFUND, SHIPPING])
        assert rendered.startswith("[1] ")
        assert "[2] " in rendered

    def test_each_passage_carries_its_locator(self):
        assert "Handbook > Refunds" in format_passages([REFUND])


class TestExtractive:
    def test_answers_from_the_passage_verbatim(self):
        answer = ExtractiveAnswerer().answer("how many days for a refund?", [REFUND])
        assert "30 days" in answer.text
        assert answer.grounded

    def test_every_quoted_sentence_carries_a_marker(self):
        answer = ExtractiveAnswerer().answer("how many days for a refund?", [REFUND])
        assert answer.text.rstrip().endswith("[1]")

    def test_the_quoted_text_exists_in_a_retrieved_passage(self):
        answer = ExtractiveAnswerer().answer("how many days for a refund?", [REFUND])
        quoted = answer.text.replace("[1]", "").strip()
        assert quoted in REFUND.passage.text

    def test_a_weakly_matching_passage_is_not_quoted_alongside_a_strong_one(self):
        """One wrong quote beside a right one is worse than the right one alone."""
        answer = ExtractiveAnswerer().answer(
            "how many days do customers have to request a refund?", [REFUND, SHIPPING]
        )
        assert "shipping" not in answer.text.lower()
        assert [c.marker for c in answer.citations] == [1]

    def test_nothing_relevant_is_a_refusal_not_a_guess(self):
        with pytest.raises(NoEvidence, match="enough of the question"):
            ExtractiveAnswerer().answer("what is the capital of Peru?", [SHIPPING])

    def test_no_passages_at_all_is_a_refusal(self):
        with pytest.raises(NoEvidence, match="no passages"):
            ExtractiveAnswerer().answer("anything", [])

    def test_a_question_of_only_stopwords_refuses(self):
        with pytest.raises(NoEvidence):
            ExtractiveAnswerer().answer("what is it", [REFUND])

    def test_backend_is_named(self):
        assert ExtractiveAnswerer().answer("refund days", [REFUND]).backend == "extractive"

    @pytest.mark.parametrize(
        "kwargs", [{"max_sentences": 0}, {"max_passages": 0}, {"min_overlap": 1.5}]
    )
    def test_bad_construction(self, kwargs):
        with pytest.raises(ValueError):
            ExtractiveAnswerer(**kwargs)


class TestMarkerParsing:
    def test_markers_in_first_appearance_order(self):
        assert parse_markers("Yes [2]. Also [1] and again [2].") == [2, 1]

    def test_no_markers(self):
        assert parse_markers("A confident sentence with no sources.") == []

    def test_adjacent_markers(self):
        assert parse_markers("Both agree [1][3].") == [1, 3]


class TestValidate:
    def test_a_cited_answer_passes(self):
        answer = validate("Thirty days [1].", [REFUND], "openai", "gpt-4o-mini", {})
        assert answer.grounded and answer.citations[0].chunk_id == "c1"

    def test_an_uncited_answer_is_rejected(self):
        """A model sounding cited is not the same as being cited."""
        with pytest.raises(NoEvidence, match="cited no usable passage"):
            validate("The refund window is thirty days.", [REFUND], "openai", "m", {})

    def test_an_answer_citing_only_out_of_range_markers_is_rejected(self):
        with pytest.raises(NoEvidence) as excinfo:
            validate("Thirty days [9].", [REFUND], "openai", "m", {})
        assert excinfo.value.detail["markers_seen"] == [9]
        assert excinfo.value.detail["passages_supplied"] == 1

    def test_the_insufficient_sentinel_is_honoured(self):
        with pytest.raises(NoEvidence, match="do not answer"):
            validate(INSUFFICIENT, [REFUND], "openai", "m", {})

    def test_an_empty_response_is_rejected(self):
        with pytest.raises(NoEvidence):
            validate("   ", [REFUND], "openai", "m", {})

    def test_usage_is_carried_through(self):
        answer = validate("Yes [1].", [REFUND], "openai", "m", {"input_tokens": 12})
        assert answer.usage["input_tokens"] == 12


class TestPrompt:
    def test_the_prompt_contains_the_numbered_passages_and_the_question(self):
        prompt = build_prompt("how long?", [REFUND, SHIPPING])
        assert "[1]" in prompt and "[2]" in prompt
        assert prompt.rstrip().endswith("how long?")


class TestLlmAdapters:
    def test_openai_adapter_validates_what_the_model_returned(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[
                            SimpleNamespace(message=SimpleNamespace(content="Thirty days [1]."))
                        ],
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
                    )
                )
            )
        )
        answer = OpenAIAnswerer(client=client).answer("how long?", [REFUND])
        assert answer.usage == {"input_tokens": 10, "output_tokens": 4}
        assert answer.backend == "openai"

    def test_openai_adapter_refuses_an_uncited_answer(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Thirty days."))],
                        usage=None,
                    )
                )
            )
        )
        with pytest.raises(NoEvidence):
            OpenAIAnswerer(client=client).answer("how long?", [REFUND])

    def test_anthropic_adapter_joins_text_blocks_only(self):
        client = SimpleNamespace(
            messages=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    content=[
                        SimpleNamespace(type="thinking", thinking="hmm"),
                        SimpleNamespace(type="text", text="Thirty days [1]."),
                    ],
                    usage=SimpleNamespace(input_tokens=8, output_tokens=3),
                )
            )
        )
        answer = AnthropicAnswerer(client=client).answer("how long?", [REFUND])
        assert answer.text == "Thirty days [1]."
        assert answer.backend == "anthropic"

    def test_adapters_refuse_before_calling_the_api_when_nothing_was_retrieved(self):
        def explode(**kw):  # pragma: no cover - must not be reached
            raise AssertionError("the API was called with no passages")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=explode)))
        with pytest.raises(NoEvidence):
            OpenAIAnswerer(client=client).answer("how long?", [])


class TestCitationDataclass:
    def test_locator_uses_the_shared_formatter(self):
        citation = Citation(
            marker=1,
            chunk_id="c",
            document_id="d",
            document_title="Handbook",
            heading="Handbook > Refunds",
            page=2,
            char_start=0,
            char_end=1,
            quote="q",
        )
        assert citation.locator == "Handbook > Refunds (p. 2)"

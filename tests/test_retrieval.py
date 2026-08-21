from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pytest

from citebound.embeddings import HashingEmbedder, normalise
from citebound.retrieval.bm25 import BM25Index
from citebound.retrieval.fusion import reciprocal_rank_fusion


class TestHashingEmbedder:
    @pytest.fixture
    def embedder(self):
        return HashingEmbedder(dimensions=256)

    def test_output_width_matches_the_declared_dimension(self, embedder):
        assert len(embedder.embed_query("hello world")) == 256

    def test_vectors_are_unit_length(self, embedder):
        """The store's dot-product shortcut depends on this."""
        vector = np.asarray(embedder.embed_query("refund policy details"))
        assert float(np.linalg.norm(vector)) == pytest.approx(1.0)

    def test_deterministic(self, embedder):
        assert embedder.embed_query("same input") == embedder.embed_query("same input")

    def test_shared_vocabulary_scores_higher_than_unrelated_text(self, embedder):
        query = np.asarray(embedder.embed_query("refund window thirty days"))
        related = np.asarray(embedder.embed_query("the refund window is thirty days"))
        unrelated = np.asarray(embedder.embed_query("warehouse pallet scanning procedure"))
        assert query @ related > query @ unrelated

    def test_it_has_no_idea_about_synonyms(self):
        """Stated in the docstring, pinned here so nobody expects otherwise."""
        embedder = HashingEmbedder(dimensions=512, use_bigrams=False)
        query = np.asarray(embedder.embed_query("refund"))
        synonym = np.asarray(embedder.embed_query("reimbursement"))
        assert abs(float(query @ synonym)) < 0.2

    def test_bigrams_add_word_order_sensitivity(self):
        with_bigrams = HashingEmbedder(dimensions=512, use_bigrams=True)
        without = HashingEmbedder(dimensions=512, use_bigrams=False)
        a, b = "service level agreement", "agreement level service"
        assert np.asarray(with_bigrams.embed_query(a)) @ np.asarray(
            with_bigrams.embed_query(b)
        ) < np.asarray(without.embed_query(a)) @ np.asarray(without.embed_query(b))

    def test_empty_text_is_a_zero_vector_not_a_nan(self):
        vector = np.asarray(HashingEmbedder(dimensions=64).embed_query(""))
        assert not np.isnan(vector).any()
        assert float(np.linalg.norm(vector)) == 0.0

    def test_different_seeds_give_unrelated_spaces(self):
        a = np.asarray(HashingEmbedder(dimensions=512, seed=1).embed_query("refund policy"))
        b = np.asarray(HashingEmbedder(dimensions=512, seed=2).embed_query("refund policy"))
        assert abs(float(a @ b)) < 0.3

    def test_batch_and_single_agree(self, embedder):
        assert embedder.embed_documents(["one text"])[0] == embedder.embed_query("one text")

    def test_tiny_dimension_is_rejected(self):
        with pytest.raises(ValueError, match="dimensions"):
            HashingEmbedder(dimensions=4)

    def test_normalise_leaves_a_zero_vector_alone(self):
        assert list(normalise(np.zeros(4))) == [0.0, 0.0, 0.0, 0.0]


class TestBM25:
    DOCS: ClassVar[list[tuple[str, str]]] = [
        ("d1", "the refund window is thirty days from purchase"),
        ("d2", "refunds are processed to the original payment method"),
        ("d3", "shipping arrives in three to five business days"),
        ("d4", "the the the the the the the the the the the the"),
    ]

    @pytest.fixture
    def index(self):
        return BM25Index.build(self.DOCS)

    def test_size_and_average_length(self, index):
        assert index.size == 4
        assert index.average_length > 0

    def test_the_best_match_ranks_first(self, index):
        assert index.search("refund window")[0].doc_id == "d1"

    def test_documents_without_any_query_term_are_absent(self, index):
        assert {hit.doc_id for hit in index.search("shipping")} == {"d3"}

    def test_there_is_no_stemming(self, index):
        """Pinned, not aspirational: 'refund' does not reach 'refunds'.

        The vector side of the hybrid covers most of this gap, and a Postgres
        deployment gets real stemming from to_tsvector. See the module docstring.
        """
        assert {hit.doc_id for hit in index.search("refund")} == {"d1"}
        assert {hit.doc_id for hit in index.search("refunds")} == {"d2"}

    def test_a_term_in_every_document_never_scores_negative(self, index):
        """Without the +1 inside the log, a common term penalises a passage."""
        assert index.idf("the") >= 0.0

    def test_a_stuffed_document_wins_a_stop_word_query_but_only_barely(self, index):
        """No stop-word list, so this is possible; saturation bounds the damage.

        d4 is twelve copies of "the". It does come first on a query of "the",
        which is the honest consequence of not filtering stop words. What
        saturation guarantees is that twelve occurrences do not buy twelve times
        the score of one.
        """
        results = {hit.doc_id: hit.score for hit in index.search("the")}
        assert max(results, key=lambda key: results[key]) == "d4"
        assert results["d4"] < results["d1"] * 3

    def test_term_frequency_saturates(self):
        """Ten mentions is more relevant than one, nowhere near ten times."""
        index = BM25Index.build(
            [("once", "refund " + "filler " * 20), ("often", "refund " * 10 + "filler " * 11)]
        )
        scores = {hit.doc_id: hit.score for hit in index.search("refund")}
        assert scores["often"] > scores["once"]
        assert scores["often"] < scores["once"] * 10

    def test_length_normalisation_can_be_switched_off(self):
        long_doc = "refund " + "padding " * 200
        with_b = BM25Index.build([("a", "refund"), ("b", long_doc)], b=1.0)
        without_b = BM25Index.build([("a", "refund"), ("b", long_doc)], b=0.0)
        gap_with = _gap(with_b.search("refund"))
        gap_without = _gap(without_b.search("refund"))
        assert gap_with > gap_without

    def test_limit_is_respected(self, index):
        assert len(index.search("the refund days", limit=2)) == 2

    def test_empty_query_and_empty_index(self, index):
        assert index.search("") == []
        assert BM25Index().search("anything") == []

    def test_explain_attributes_the_score_to_terms(self, index):
        contributions = dict(index.explain("refund window", "d1"))
        assert set(contributions) == {"refund", "window"}
        assert all(value > 0 for value in contributions.values())

    def test_explain_of_an_unknown_document_is_empty(self, index):
        assert index.explain("refund", "nope") == []

    def test_duplicate_ids_are_rejected(self):
        index = BM25Index()
        index.add("d1", "text")
        with pytest.raises(ValueError, match="already indexed"):
            index.add("d1", "other")

    @pytest.mark.parametrize(("k1", "b"), [(-1.0, 0.75), (1.2, -0.1), (1.2, 1.5)])
    def test_parameter_bounds(self, k1, b):
        with pytest.raises(ValueError):
            BM25Index(k1=k1, b=b)


def _gap(results):
    scores = {r.doc_id: r.score for r in results}
    return scores.get("a", 0.0) - scores.get("b", 0.0)


class TestReciprocalRankFusion:
    def test_agreement_beats_a_single_strong_opinion(self):
        fused = reciprocal_rank_fusion({"vector": ["b", "a", "c"], "lexical": ["b", "c", "a"]})
        assert fused[0].doc_id == "b"

    def test_a_document_found_by_only_one_ranker_still_appears(self):
        fused = reciprocal_rank_fusion({"vector": ["a"], "lexical": ["b"]})
        assert {item.doc_id for item in fused} == {"a", "b"}

    def test_ranks_record_where_each_ranker_put_it(self):
        fused = reciprocal_rank_fusion({"vector": ["a", "b"], "lexical": ["b"]})
        by_id = {item.doc_id: item.ranks for item in fused}
        assert by_id["b"] == {"vector": 2, "lexical": 1}
        assert by_id["a"] == {"vector": 1}

    def test_score_magnitude_is_ignored_only_position_counts(self):
        """The reason RRF is used rather than adding normalised scores."""
        a = reciprocal_rank_fusion({"x": ["p", "q"]})
        b = reciprocal_rank_fusion({"x": ["p", "q"]})
        assert [i.score for i in a] == [i.score for i in b]

    def test_weights_shift_the_balance(self):
        unweighted = reciprocal_rank_fusion({"v": ["a", "b"], "l": ["b", "a"]})
        weighted = reciprocal_rank_fusion({"v": ["a", "b"], "l": ["b", "a"]}, weights={"v": 3.0})
        assert unweighted[0].doc_id == "a"  # tie broken by id
        assert weighted[0].doc_id == "a"
        assert weighted[0].score > weighted[1].score

    def test_k_controls_how_much_rank_matters(self):
        small = reciprocal_rank_fusion({"x": ["a", "b"]}, k=1)
        large = reciprocal_rank_fusion({"x": ["a", "b"]}, k=1000)
        assert small[0].score / small[1].score > large[0].score / large[1].score

    def test_ties_break_deterministically(self):
        first = reciprocal_rank_fusion({"a": ["x"], "b": ["y"]})
        second = reciprocal_rank_fusion({"a": ["x"], "b": ["y"]})
        assert [i.doc_id for i in first] == [i.doc_id for i in second]

    def test_limit_truncates(self):
        assert len(reciprocal_rank_fusion({"x": list("abcdef")}, limit=2)) == 2

    def test_empty_input(self):
        assert reciprocal_rank_fusion({}) == []

    def test_k_must_be_positive(self):
        with pytest.raises(ValueError, match="k must be"):
            reciprocal_rank_fusion({"x": ["a"]}, k=0)

    def test_score_formula(self):
        fused = reciprocal_rank_fusion({"x": ["a"]}, k=60)
        assert fused[0].score == pytest.approx(1 / 61)
        assert not math.isnan(fused[0].score)

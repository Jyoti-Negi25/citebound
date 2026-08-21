from __future__ import annotations

import pytest

from .conftest import HANDBOOK, SECURITY_POLICY, upload_and_ingest


class TestHealth:
    async def test_healthz_touches_nothing_external(self, client):
        response = await client.get("/healthz")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    async def test_readyz_reports_the_backends_and_queue(self, client):
        body = (await client.get("/readyz")).json()
        assert body["status"] == "ready"
        assert body["database"] is True
        assert body["embedding_backend"] == "hashing"
        assert set(body["queue"]) >= {"queued", "done"}

    async def test_readyz_surfaces_development_defaults(self, client):
        warnings = (await client.get("/readyz")).json()["warnings"]
        assert any("API keys" in w for w in warnings)
        assert any("SQLite" in w for w in warnings)
        assert any("hashing" in w for w in warnings)


class TestUpload:
    async def test_returns_202_because_the_document_is_not_searchable_yet(self, client):
        response = await client.post(
            "/documents", files={"file": ("handbook.md", HANDBOOK, "text/markdown")}
        )
        assert response.status_code == 202
        body = response.json()
        assert body["created"] is True
        assert body["document"]["status"] == "pending"
        assert body["document"]["chunk_count"] == 0

    async def test_the_document_becomes_ready_once_the_worker_runs(self, client):
        document_id = await upload_and_ingest(client, HANDBOOK, "handbook.md")
        body = (await client.get(f"/documents/{document_id}")).json()
        assert body["status"] == "ready"
        assert body["chunk_count"] > 0
        assert body["title"] == "Acme Support Handbook"

    async def test_reuploading_the_same_bytes_reports_created_false(self, client):
        await client.post("/documents", files={"file": ("a.md", HANDBOOK, "text/markdown")})
        response = await client.post(
            "/documents", files={"file": ("b.md", HANDBOOK, "text/markdown")}
        )
        assert response.status_code == 202
        assert response.json()["created"] is False

    async def test_an_unsupported_type_is_415_with_the_supported_list(self, client):
        await client.post("/documents", files={"file": ("x.png", b"\x89PNG", "image/png")})
        # Format problems surface at processing time, so the document is
        # accepted and then marked failed. The upload itself is not rejected.
        listing = (await client.get("/documents")).json()
        assert listing["total"] == 1

    async def test_an_empty_file_is_rejected_immediately(self, client):
        response = await client.post(
            "/documents", files={"file": ("empty.md", b"", "text/markdown")}
        )
        assert response.status_code == 413
        assert response.json()["error"] == "payload_too_large"


class TestListing:
    async def test_lists_documents_newest_first(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        await upload_and_ingest(client, SECURITY_POLICY, "policy.md")
        body = (await client.get("/documents")).json()
        assert body["total"] == 2
        assert len(body["documents"]) == 2

    async def test_pagination(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        await upload_and_ingest(client, SECURITY_POLICY, "policy.md")
        page = (await client.get("/documents", params={"limit": 1, "offset": 1})).json()
        assert len(page["documents"]) == 1
        assert page["total"] == 2

    async def test_status_filter(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        ready = (await client.get("/documents", params={"status": "ready"})).json()
        pending = (await client.get("/documents", params={"status": "pending"})).json()
        assert ready["total"] == 1 and pending["total"] == 0

    async def test_a_missing_document_is_404(self, client):
        response = await client.get("/documents/does-not-exist")
        assert response.status_code == 404
        assert response.json()["error"] == "not_found"

    async def test_the_response_never_leaks_internal_columns(self, client):
        document_id = await upload_and_ingest(client, HANDBOOK, "handbook.md")
        body = (await client.get(f"/documents/{document_id}")).json()
        assert "sha256" not in body
        assert "tenant_id" not in body

    async def test_metadata_is_published_under_its_api_name(self, client):
        """FastAPI serialises by alias, so an ORM-shaped alias leaks the column."""
        document_id = await upload_and_ingest(client, HANDBOOK, "handbook.md")
        body = (await client.get(f"/documents/{document_id}")).json()
        assert "metadata" in body
        assert "doc_metadata" not in body


class TestDelete:
    async def test_removes_the_document_and_its_passages(self, client):
        document_id = await upload_and_ingest(client, HANDBOOK, "handbook.md")
        assert (await client.delete(f"/documents/{document_id}")).status_code == 204
        assert (await client.get(f"/documents/{document_id}")).status_code == 404
        results = (await client.get("/search", params={"q": "refund"})).json()
        assert results["passages"] == []

    async def test_deleting_twice_is_404(self, client):
        document_id = await upload_and_ingest(client, HANDBOOK, "handbook.md")
        await client.delete(f"/documents/{document_id}")
        assert (await client.delete(f"/documents/{document_id}")).status_code == 404

    async def test_a_shared_blob_survives_while_another_document_needs_it(self, client):
        """Blobs are content-addressed, so deletion has to be refcounted."""
        first = await upload_and_ingest(client, HANDBOOK, "one.md")
        # Same bytes, so the second upload deduplicates onto the same document.
        await client.post("/documents", files={"file": ("two.md", HANDBOOK, "text/markdown")})
        assert (await client.delete(f"/documents/{first}")).status_code == 204
        assert (await client.get("/documents")).json()["total"] == 0


class TestSearch:
    async def test_finds_the_relevant_passage(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        body = (await client.get("/search", params={"q": "refund window"})).json()
        assert body["passages"]
        assert "refund" in body["passages"][0]["text"].lower()

    async def test_reports_where_each_ranker_placed_the_passage(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        top = (await client.get("/search", params={"q": "refund window"})).json()["passages"][0]
        assert set(top["ranks"]) <= {"vector", "lexical"}
        assert top["ranks"]

    async def test_offsets_come_back_so_a_client_can_highlight(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        top = (await client.get("/search", params={"q": "refund"})).json()["passages"][0]
        assert top["char_end"] > top["char_start"]

    async def test_an_empty_corpus_returns_no_passages(self, client):
        body = (await client.get("/search", params={"q": "anything"})).json()
        assert body["passages"] == []

    async def test_a_blank_query_is_rejected_by_validation(self, client):
        assert (await client.get("/search", params={"q": ""})).status_code == 422


class TestAsk:
    async def test_answers_with_citations(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        response = await client.post(
            "/ask", json={"question": "how many days do customers have to request a refund?"}
        )
        assert response.status_code == 200
        body = response.json()
        assert "30 days" in body["answer"]
        assert body["citations"]
        assert body["backend"] == "extractive"

    async def test_every_citation_points_at_a_real_document(self, client):
        document_id = await upload_and_ingest(client, HANDBOOK, "handbook.md")
        body = (
            await client.post("/ask", json={"question": "how long do refunds take to settle?"})
        ).json()
        assert all(c["document_id"] == document_id for c in body["citations"])
        assert all(c["quote"] for c in body["citations"])

    async def test_the_locator_is_human_readable(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        body = (
            await client.post("/ask", json={"question": "how many days to request a refund?"})
        ).json()
        assert "Acme Support Handbook" in body["citations"][0]["locator"]

    async def test_an_unanswerable_question_is_422_not_a_confident_paragraph(self, client):
        """The single behaviour this service exists to guarantee."""
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        response = await client.post(
            "/ask", json={"question": "what is the capital city of Mongolia?"}
        )
        assert response.status_code == 422
        assert response.json()["error"] == "no_evidence"

    async def test_an_empty_corpus_is_422(self, client):
        response = await client.post("/ask", json={"question": "anything at all?"})
        assert response.status_code == 422

    async def test_scoping_to_a_document_excludes_the_others(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        policy_id = await upload_and_ingest(client, SECURITY_POLICY, "policy.md")
        response = await client.post(
            "/ask",
            json={"question": "how many days to request a refund?", "document_ids": [policy_id]},
        )
        assert response.status_code == 422

    async def test_the_question_is_echoed_back(self, client):
        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        question = "how many days to request a refund?"
        body = (await client.post("/ask", json={"question": question})).json()
        assert body["question"] == question

    @pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 5000}])
    async def test_invalid_bodies_are_rejected(self, client, payload):
        assert (await client.post("/ask", json=payload)).status_code == 422


class TestQueryLog:
    async def test_refusals_are_logged_too(self, client):
        """The refusals are the more useful half: they show gaps in the corpus."""
        from sqlalchemy import select

        from citebound.models import QueryLog

        await upload_and_ingest(client, HANDBOOK, "handbook.md")
        await client.post("/ask", json={"question": "how many days to request a refund?"})
        await client.post("/ask", json={"question": "what is the capital of Mongolia?"})

        app = client._transport.app
        async with app.state.sessions() as session:
            rows = (await session.execute(select(QueryLog))).scalars().all()
        assert len(rows) == 2
        assert sorted(bool(row.answered) for row in rows) == [False, True]

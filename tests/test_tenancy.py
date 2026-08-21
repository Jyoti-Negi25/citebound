"""Authentication and tenant isolation.

The most important tests in the suite. Everything else being wrong produces a
bad answer; this being wrong shows one customer another customer's documents.
"""

from __future__ import annotations

import pytest

from .conftest import HANDBOOK, SECURITY_POLICY, upload_and_ingest

ACME = {"X-API-Key": "key-acme"}
GLOBEX = {"X-API-Key": "key-globex"}


class TestAuthentication:
    async def test_a_request_without_a_key_is_401(self, authed_client):
        assert (await authed_client.get("/documents")).status_code == 401

    async def test_a_wrong_key_is_401(self, authed_client):
        response = await authed_client.get("/documents", headers={"X-API-Key": "nope"})
        assert response.status_code == 401
        assert response.json()["error"] == "unauthorized"

    async def test_a_valid_key_is_accepted(self, authed_client):
        assert (await authed_client.get("/documents", headers=ACME)).status_code == 200

    async def test_health_does_not_require_a_key(self, authed_client):
        assert (await authed_client.get("/healthz")).status_code == 200

    async def test_authentication_is_off_when_no_keys_are_configured(self, client):
        assert (await client.get("/documents")).status_code == 200

    async def test_the_error_does_not_echo_the_supplied_key(self, authed_client):
        response = await authed_client.get(
            "/documents", headers={"X-API-Key": "secret-guess-12345"}
        )
        assert "secret-guess-12345" not in response.text


class TestIsolation:
    async def test_a_tenant_only_lists_its_own_documents(self, authed_client):
        await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        await upload_and_ingest(authed_client, SECURITY_POLICY, "policy.md", GLOBEX)

        acme = (await authed_client.get("/documents", headers=ACME)).json()
        globex = (await authed_client.get("/documents", headers=GLOBEX)).json()
        assert acme["total"] == 1 and globex["total"] == 1
        assert acme["documents"][0]["title"] == "Acme Support Handbook"
        assert globex["documents"][0]["title"] == "Security Policy"

    async def test_fetching_another_tenants_document_by_id_is_404_not_403(self, authed_client):
        """403 would confirm the id is real to someone guessing."""
        document_id = await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        response = await authed_client.get(f"/documents/{document_id}", headers=GLOBEX)
        assert response.status_code == 404

    async def test_deleting_another_tenants_document_is_404_and_changes_nothing(
        self, authed_client
    ):
        document_id = await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        assert (
            await authed_client.delete(f"/documents/{document_id}", headers=GLOBEX)
        ).status_code == 404
        assert (
            await authed_client.get(f"/documents/{document_id}", headers=ACME)
        ).status_code == 200

    async def test_search_never_crosses_the_tenant_boundary(self, authed_client):
        """Note what is asserted: ownership, not emptiness.

        Vector search always returns its top-k, so asking Acme about an incident
        commander returns Acme's own passages, weakly matched. That is correct
        behaviour for a debugging endpoint with no relevance floor. The property
        that matters is that every row belongs to the caller.
        """
        await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        await upload_and_ingest(authed_client, SECURITY_POLICY, "policy.md", GLOBEX)

        query = {"q": "incident commander acknowledged within fifteen minutes"}
        acme = (await authed_client.get("/search", params=query, headers=ACME)).json()
        globex = (await authed_client.get("/search", params=query, headers=GLOBEX)).json()

        assert all(p["document_title"] == "Acme Support Handbook" for p in acme["passages"])
        assert all(p["document_title"] == "Security Policy" for p in globex["passages"])
        # And only the tenant that owns the policy actually matches it well.
        assert globex["passages"][0]["score"] > 0
        assert "incident" in globex["passages"][0]["text"].lower()
        assert not any("incident" in p["text"].lower() for p in acme["passages"])

    async def test_ask_never_crosses_the_tenant_boundary(self, authed_client):
        await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        await upload_and_ingest(authed_client, SECURITY_POLICY, "policy.md", GLOBEX)

        acme = await authed_client.post(
            "/ask",
            json={"question": "how quickly must a severity one incident be acknowledged?"},
            headers=ACME,
        )
        globex = await authed_client.post(
            "/ask",
            json={"question": "how quickly must a severity one incident be acknowledged?"},
            headers=GLOBEX,
        )
        assert acme.status_code == 422
        assert globex.status_code == 200
        assert "fifteen minutes" in globex.json()["answer"]

    async def test_identical_files_in_two_tenants_stay_separate(self, authed_client):
        acme_id = await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        globex_id = await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", GLOBEX)
        assert acme_id != globex_id

        await authed_client.delete(f"/documents/{acme_id}", headers=ACME)
        # Deleting one tenant's copy must not remove the other's.
        assert (
            await authed_client.get(f"/documents/{globex_id}", headers=GLOBEX)
        ).status_code == 200
        results = (
            await authed_client.get("/search", params={"q": "refund"}, headers=GLOBEX)
        ).json()
        assert results["passages"]

    async def test_a_citation_never_names_another_tenants_document(self, authed_client):
        await upload_and_ingest(authed_client, HANDBOOK, "handbook.md", ACME)
        await upload_and_ingest(authed_client, SECURITY_POLICY, "policy.md", GLOBEX)
        body = (
            await authed_client.post(
                "/ask", json={"question": "how many days to request a refund?"}, headers=ACME
            )
        ).json()
        assert all(c["document_title"] == "Acme Support Handbook" for c in body["citations"])


class TestKeyMapping:
    @pytest.mark.parametrize(
        ("configured", "key", "expected"),
        [
            ("k1:acme", "k1", "acme"),
            ("k1", "k1", "default"),
            ("k1:acme,k2:globex", "k2", "globex"),
            ("  k1 : acme  ", "k1", "acme"),
        ],
    )
    def test_key_to_tenant(self, configured, key, expected):
        from citebound.config import Settings

        settings = Settings(api_keys=configured)
        assert settings.api_key_map[key] == expected

    def test_blank_entries_are_ignored(self):
        from citebound.config import Settings

        assert Settings(api_keys="k1:acme,,  ,").api_key_map == {"k1": "acme"}

    def test_no_keys_means_auth_disabled(self):
        from citebound.config import Settings

        assert Settings(api_keys="").auth_enabled is False

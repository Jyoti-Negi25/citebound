"""Integration tests against a real Postgres with pgvector.

Skipped unless ``CITEBOUND_TEST_DATABASE_URL`` is set. Everything else in the
suite runs on SQLite, which exercises the generic code paths but says nothing
about the two places the Postgres backend genuinely differs: the pgvector
distance operator and ``ts_rank_cd``. Those are the paths that run in
production, so they get their own job in CI:

    docker run -d -p 55432:5432 -e POSTGRES_PASSWORD=citebound \\
        -e POSTGRES_USER=citebound -e POSTGRES_DB=citebound \\
        pgvector/pgvector:pg16
    export CITEBOUND_TEST_DATABASE_URL=\\
        postgresql+asyncpg://citebound:citebound@localhost:55432/citebound
    pytest tests/test_postgres.py
"""

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import text

from citebound.config import Settings
from citebound.db import create_all, make_engine, make_sessionmaker, session_scope
from citebound.embeddings import HashingEmbedder
from citebound.ingest import IngestionService
from citebound.retrieval.service import Retriever
from citebound.store.sql import SqlChunkStore

from .conftest import HANDBOOK, SECURITY_POLICY

DATABASE_URL = os.getenv("CITEBOUND_TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="set CITEBOUND_TEST_DATABASE_URL to run the Postgres tests"
)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        database_url=DATABASE_URL or "",
        embedding_backend="hashing",
        embedding_dimensions=512,
        answer_backend="extractive",
        chunk_tokens=120,
        chunk_overlap_tokens=24,
    )


@pytest_asyncio.fixture
async def pg(settings):
    """A clean schema per test, in its own namespace.

    Every test gets a throwaway schema rather than truncating shared tables.
    Truncation between tests leaves sequences, extensions and search paths in
    whatever state the last test left them, and the failures that causes surface
    as an unrelated test failing later.
    """
    engine = make_engine(settings)
    schema = f"cb_{uuid.uuid4().hex[:12]}"
    async with engine.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        await connection.execute(text(f'SET search_path TO "{schema}", public'))
    await engine.dispose()

    engine = make_engine(settings)
    engine = engine.execution_options(schema_translate_map={None: schema})
    await create_all(engine)
    sessions = make_sessionmaker(engine)
    try:
        yield sessions, engine, schema
    finally:
        await engine.dispose()
        cleanup = make_engine(settings)
        async with cleanup.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await cleanup.dispose()


@pytest_asyncio.fixture
async def loaded(pg, settings):
    sessions, _engine, _schema = pg
    store = SqlChunkStore(dialect="postgresql")
    embedder = HashingEmbedder(dimensions=settings.embedding_dimensions)
    service = IngestionService(store, embedder, settings)

    for payload, name in ((HANDBOOK, "handbook.md"), (SECURITY_POLICY, "policy.md")):
        async with session_scope(sessions) as session:
            document, _ = await service.register(
                session, tenant_id="acme", data=payload, filename=name
            )
            document_id = document.id
        async with session_scope(sessions) as session:
            await service.process(session, document_id=document_id)

    return sessions, store, embedder


class TestSchema:
    async def test_the_embedding_column_is_a_real_vector_type(self, pg):
        sessions, _engine, schema = pg
        async with session_scope(sessions) as session:
            # Scoped to the current schema: an unqualified query would also
            # match the copy another test left in public.
            # Scoped to this test's schema: an unqualified query would also
            # match the copy the migration tests leave in public.
            result = await session.execute(
                text(
                    "SELECT udt_name FROM information_schema.columns "
                    "WHERE table_schema = :schema "
                    "AND table_name = 'chunks' AND column_name = 'embedding'"
                ),
                {"schema": schema},
            )
            assert result.scalar_one() == "vector"

    async def test_the_extension_is_installed(self, pg):
        sessions, _engine, _schema = pg
        async with session_scope(sessions) as session:
            result = await session.execute(
                text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
            )
            assert result.scalar_one() == 1


class TestVectorSearch:
    async def test_pgvector_finds_the_relevant_passage(self, loaded):
        sessions, store, embedder = loaded
        async with session_scope(sessions) as session:
            hits = await store.vector_search(
                session,
                tenant_id="acme",
                query=embedder.embed_query("refund window thirty days"),
                limit=5,
            )
        assert hits
        assert all(-1.0001 <= hit.score <= 1.0001 for hit in hits)

    async def test_scores_are_cosine_similarities_ordered_descending(self, loaded):
        sessions, store, embedder = loaded
        async with session_scope(sessions) as session:
            hits = await store.vector_search(
                session, tenant_id="acme", query=embedder.embed_query("refund"), limit=5
            )
        scores = [hit.score for hit in hits]
        assert scores == sorted(scores, reverse=True)

    async def test_pgvector_agrees_with_the_in_process_scan(self, loaded, settings):
        """The two backends must rank the same corpus the same way."""
        sessions, store, embedder = loaded
        query = embedder.embed_query("how long do refunds take to settle")

        async with session_scope(sessions) as session:
            postgres = await store.vector_search(session, tenant_id="acme", query=query, limit=5)
            generic_store = SqlChunkStore(dialect="sqlite")
            generic = await generic_store.vector_search(
                session, tenant_id="acme", query=query, limit=5
            )

        assert [hit.chunk_id for hit in postgres] == [hit.chunk_id for hit in generic]
        for a, b in zip(postgres, generic, strict=True):
            assert a.score == pytest.approx(b.score, abs=1e-5)

    async def test_another_tenant_sees_nothing(self, loaded, embedder=None):
        sessions, store, embedder = loaded
        async with session_scope(sessions) as session:
            hits = await store.vector_search(
                session, tenant_id="globex", query=embedder.embed_query("refund"), limit=5
            )
        assert hits == []


class TestLexicalSearch:
    async def test_ts_rank_finds_the_relevant_passage(self, loaded):
        sessions, store, _ = loaded
        async with session_scope(sessions) as session:
            hits = await store.lexical_search(
                session, tenant_id="acme", query="refund purchase", limit=5
            )
        assert hits
        assert all(hit.score > 0 for hit in hits)

    async def test_postgres_requires_every_term_where_bm25_requires_any(self, loaded):
        """plainto_tsquery is conjunctive; BM25 is disjunctive.

        "refund window" matches nothing here because no passage contains the
        word "window", even though several are about refunds. The BM25 backend
        would return those passages. The two lexical backends disagree about
        recall itself, not only about scoring, which is the strongest reason
        fusion reads ranks rather than scores.
        """
        sessions, store, _ = loaded
        async with session_scope(sessions) as session:
            both_terms = await store.lexical_search(
                session, tenant_id="acme", query="refund window", limit=5
            )
            one_term = await store.lexical_search(
                session, tenant_id="acme", query="refund", limit=5
            )
        assert both_terms == []
        assert one_term

    async def test_postgres_stems_where_the_bm25_backend_does_not(self, loaded):
        """to_tsvector('english') matches 'refunds' from 'refund'.

        The in-process BM25 index does not, which is exactly why the two are
        fused by rank rather than by score: they do not even agree on what a
        match is, let alone on how to score one.
        """
        sessions, store, _ = loaded
        async with session_scope(sessions) as session:
            singular = await store.lexical_search(
                session, tenant_id="acme", query="refund", limit=10
            )
            plural = await store.lexical_search(
                session, tenant_id="acme", query="refunds", limit=10
            )
        assert {hit.chunk_id for hit in singular} == {hit.chunk_id for hit in plural}

    async def test_a_query_matching_nothing_returns_nothing(self, loaded):
        sessions, store, _ = loaded
        async with session_scope(sessions) as session:
            hits = await store.lexical_search(session, tenant_id="acme", query="zzzzqqqq", limit=5)
        assert hits == []

    async def test_tenant_scoped(self, loaded):
        sessions, store, _ = loaded
        async with session_scope(sessions) as session:
            hits = await store.lexical_search(session, tenant_id="globex", query="refund", limit=5)
        assert hits == []


class TestHybridOnPostgres:
    async def test_end_to_end_retrieval_and_answering(self, loaded):
        from citebound.answering.extractive import ExtractiveAnswerer

        sessions, store, embedder = loaded
        retriever = Retriever(store, embedder)
        async with session_scope(sessions) as session:
            hits = await retriever.search(
                session,
                tenant_id="acme",
                query="how many days do customers have to request a refund?",
                limit=5,
            )
        assert hits
        answer = ExtractiveAnswerer().answer(
            "how many days do customers have to request a refund?", hits
        )
        assert "30 days" in answer.text
        assert answer.citations

    async def test_both_rankers_contribute(self, loaded):
        sessions, store, embedder = loaded
        retriever = Retriever(store, embedder)
        async with session_scope(sessions) as session:
            hits = await retriever.search(
                session, tenant_id="acme", query="refund purchase", limit=5
            )
        seen = {name for hit in hits for name in hit.ranks}
        assert seen == {"vector", "lexical"}

    async def test_a_lexically_unmatchable_query_still_returns_vector_results(self, loaded):
        """One ranker finding nothing must not empty the whole result."""
        sessions, store, embedder = loaded
        retriever = Retriever(store, embedder)
        async with session_scope(sessions) as session:
            hits = await retriever.search(
                session, tenant_id="acme", query="reimbursement timeframe", limit=5
            )
        assert hits
        assert {name for hit in hits for name in hit.ranks} == {"vector"}


class TestJobQueue:
    async def test_skip_locked_lets_two_workers_share_a_queue(self, pg, settings):
        """The reason the queue lives in the database at all."""
        from citebound import jobs

        sessions, _engine, _schema = pg
        store = SqlChunkStore(dialect="postgresql")
        embedder = HashingEmbedder(dimensions=settings.embedding_dimensions)
        service = IngestionService(store, embedder, settings)

        async with session_scope(sessions) as session:
            for index in range(4):
                await service.register(
                    session,
                    tenant_id="acme",
                    data=HANDBOOK.replace(b"Acme", b"Acme %d" % index),
                    filename=f"doc{index}.md",
                )

        first = sessions()
        second = sessions()
        try:
            claimed_first = await jobs.claim(first, worker_id="w1", limit=2)
            claimed_second = await jobs.claim(second, worker_id="w2", limit=2)
            ids_first = {job.id for job in claimed_first}
            ids_second = {job.id for job in claimed_second}
            assert len(ids_first) == 2
            assert len(ids_second) == 2
            # The whole point: no job is handed to both workers.
            assert ids_first.isdisjoint(ids_second)
        finally:
            await first.rollback()
            await second.rollback()
            await first.close()
            await second.close()


class TestMigrations:
    """The migration and the models must not drift apart.

    Nothing else catches this. Every other test builds its schema from
    ``Base.metadata``, so a column added to a model without a matching migration
    passes the whole suite and then fails on deploy.

    This one runs Alembic for real against the default schema and then asks
    autogenerate whether anything is still missing. It takes the schema over
    exclusively for the duration, so it is the one test here that cannot run
    concurrently with another against the same database.
    """

    @pytest.fixture
    def alembic_config(self, monkeypatch):
        from pathlib import Path

        from alembic.config import Config

        from citebound.config import get_settings

        root = Path(__file__).resolve().parents[1]
        monkeypatch.setenv("CITEBOUND_DATABASE_URL", DATABASE_URL or "")
        get_settings.cache_clear()
        config = Config(str(root / "alembic.ini"))
        config.set_main_option("script_location", str(root / "migrations"))
        config.set_main_option("sqlalchemy.url", DATABASE_URL or "")
        yield config
        get_settings.cache_clear()

    @pytest_asyncio.fixture
    async def clean_schema(self, settings):
        async def reset() -> None:
            engine = make_engine(settings)
            async with engine.begin() as connection:
                await connection.execute(text("DROP SCHEMA public CASCADE"))
                await connection.execute(text("CREATE SCHEMA public"))
                await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await engine.dispose()

        await reset()
        yield
        await reset()

    async def test_upgrade_then_autogenerate_finds_nothing_to_do(
        self, alembic_config, clean_schema, settings
    ):
        import asyncio

        from alembic import command
        from alembic.autogenerate import compare_metadata
        from alembic.migration import MigrationContext

        from citebound.models import Base

        await asyncio.to_thread(command.upgrade, alembic_config, "head")

        def diff(connection) -> list:
            context = MigrationContext.configure(
                connection, opts={"compare_type": True, "include_schemas": False}
            )
            return compare_metadata(context, Base.metadata)

        engine = make_engine(settings)
        async with engine.connect() as connection:
            differences = await connection.run_sync(diff)
        await engine.dispose()

        # Two things are expected to be present in the database and absent from
        # the models, and both are deliberate. The HNSW and full-text indexes
        # are Postgres-only, so declaring them on the shared metadata would make
        # create_all try to build them on SQLite. They live in the migration
        # instead, and are allow-listed here rather than silently ignored.
        expected_extras = ("alembic_version", "ix_chunks_embedding_hnsw", "ix_chunks_text_fts")
        real = [d for d in differences if not any(name in str(d) for name in expected_extras)]
        assert real == [], f"migration has drifted from the models: {real}"

        # And confirm the allow-listed indexes really are there, so the
        # allow-list cannot quietly hide their absence.
        engine = make_engine(settings)
        async with engine.connect() as connection:
            names = (
                (
                    await connection.execute(
                        text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")
                    )
                )
                .scalars()
                .all()
            )
        await engine.dispose()
        assert {"ix_chunks_embedding_hnsw", "ix_chunks_text_fts"} <= set(names)

    async def test_downgrade_removes_everything_it_created(
        self, alembic_config, clean_schema, settings
    ):
        import asyncio

        from alembic import command

        await asyncio.to_thread(command.upgrade, alembic_config, "head")
        await asyncio.to_thread(command.downgrade, alembic_config, "base")

        engine = make_engine(settings)
        async with engine.connect() as connection:
            remaining = (
                (
                    await connection.execute(
                        text(
                            "SELECT table_name FROM information_schema.tables "
                            "WHERE table_schema = 'public'"
                        )
                    )
                )
                .scalars()
                .all()
            )
        await engine.dispose()
        assert set(remaining) <= {"alembic_version"}

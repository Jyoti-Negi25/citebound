from __future__ import annotations

import pytest
from pydantic import ValidationError

from citebound.config import Settings


class TestDefaults:
    def test_runs_on_a_laptop_with_nothing_configured(self):
        settings = Settings()
        assert settings.database_url.startswith("sqlite")
        assert settings.embedding_backend == "hashing"
        assert settings.answer_backend == "extractive"

    def test_postgres_detection(self):
        assert Settings(database_url="postgresql+asyncpg://x/y").is_postgres
        assert not Settings(database_url="sqlite+aiosqlite:///x.db").is_postgres


class TestValidation:
    def test_overlap_larger_than_the_chunk_is_rejected(self):
        """Equal or larger overlap means the chunk window never advances."""
        with pytest.raises(ValidationError, match="smaller than chunk_tokens"):
            Settings(chunk_tokens=100, chunk_overlap_tokens=100)

    def test_overlap_smaller_than_the_chunk_is_fine(self):
        assert Settings(chunk_tokens=100, chunk_overlap_tokens=99).chunk_overlap_tokens == 99

    @pytest.mark.parametrize("value", [0, 10_000])
    def test_chunk_size_bounds(self, value):
        with pytest.raises(ValidationError):
            Settings(chunk_tokens=value)

    def test_unknown_backend_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings(embedding_backend="word2vec")

    def test_negative_relevance_floor_is_rejected(self):
        with pytest.raises(ValidationError):
            Settings(relevance_floor=-1.0)


class TestProductionWarnings:
    def test_every_development_default_is_named(self):
        warnings = Settings().production_warnings()
        assert len(warnings) == 4

    def test_a_production_shaped_config_is_quiet(self):
        settings = Settings(
            database_url="postgresql+asyncpg://user:pw@db/citebound",
            api_keys="k:acme",
            embedding_backend="openai",
            answer_backend="openai",
        )
        assert settings.production_warnings() == []

    def test_each_default_contributes_exactly_one_warning(self):
        base = Settings(
            database_url="postgresql+asyncpg://db/x",
            api_keys="k:acme",
            embedding_backend="openai",
            answer_backend="openai",
        )
        assert base.production_warnings() == []
        assert len(base.model_copy(update={"api_keys": ""}).production_warnings()) == 1
        assert (
            len(base.model_copy(update={"embedding_backend": "hashing"}).production_warnings()) == 1
        )


class TestEnvironment:
    def test_values_come_from_the_prefixed_environment(self, monkeypatch):
        monkeypatch.setenv("CITEBOUND_CHUNK_TOKENS", "512")
        monkeypatch.setenv("CITEBOUND_API_KEYS", "k:acme")
        settings = Settings()
        assert settings.chunk_tokens == 512
        assert settings.api_key_map == {"k": "acme"}

    def test_unknown_variables_are_ignored_rather_than_fatal(self, monkeypatch):
        monkeypatch.setenv("CITEBOUND_SOMETHING_ELSE", "x")
        assert Settings().chunk_tokens == 320

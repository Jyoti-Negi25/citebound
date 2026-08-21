from __future__ import annotations

import json

import pytest

from citebound.cli import main

from .conftest import HANDBOOK, SECURITY_POLICY


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("CITEBOUND_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("CITEBOUND_EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("CITEBOUND_ANSWER_BACKEND", "extractive")
    from citebound.config import get_settings

    get_settings.cache_clear()
    handbook = tmp_path / "handbook.md"
    handbook.write_bytes(HANDBOOK)
    policy = tmp_path / "policy.md"
    policy.write_bytes(SECURITY_POLICY)
    yield tmp_path
    get_settings.cache_clear()


class TestIngest:
    def test_reports_the_chunk_count(self, workspace, capsys):
        assert main(["ingest", str(workspace / "handbook.md")]) == 0
        out = capsys.readouterr().out
        assert "handbook.md:" in out and "chunks" in out

    def test_a_second_ingest_of_the_same_file_is_a_no_op(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        main(["ingest", str(workspace / "handbook.md")])
        assert "already indexed" in capsys.readouterr().out

    def test_multiple_files(self, workspace, capsys):
        assert main(["ingest", str(workspace / "handbook.md"), str(workspace / "policy.md")]) == 0

    def test_a_missing_path_is_reported_and_exits_nonzero(self, workspace, capsys):
        assert main(["ingest", str(workspace / "nope.md")]) == 1
        assert "not a file" in capsys.readouterr().err


class TestSearch:
    def test_prints_ranked_passages_with_their_locators(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        assert main(["search", "refund window"]) == 0
        out = capsys.readouterr().out
        assert "[1]" in out and "Acme Support Handbook" in out
        assert "score=" in out

    def test_the_locator_does_not_repeat_the_title(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        main(["search", "refund window"])
        out = capsys.readouterr().out
        assert "Acme Support Handbook > Acme Support Handbook" not in out

    def test_json_output_is_machine_readable(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        capsys.readouterr()  # discard the ingest line
        main(["search", "refund", "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert payload and {"chunk_id", "score", "ranks"} <= set(payload[0])

    def test_an_empty_index_says_so(self, workspace, capsys):
        assert main(["search", "anything"]) == 0
        assert "no passages matched" in capsys.readouterr().out


class TestAsk:
    def test_prints_the_answer_and_its_citations(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        assert main(["ask", "how many days do customers have to request a refund?"]) == 0
        out = capsys.readouterr().out
        assert "30 days" in out
        assert "[1] Acme Support Handbook" in out

    def test_json_output(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        capsys.readouterr()  # discard the ingest line
        main(["ask", "how many days to request a refund?", "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert payload["citations"] and payload["backend"] == "extractive"

    def test_an_unanswerable_question_exits_nonzero(self, workspace, capsys):
        main(["ingest", str(workspace / "handbook.md")])
        assert main(["ask", "what is the capital of Mongolia?"]) == 1
        assert "no_evidence" in capsys.readouterr().err


class TestTenants:
    def test_documents_ingested_under_one_tenant_are_invisible_to_another(self, workspace, capsys):
        main(["--tenant", "acme", "ingest", str(workspace / "handbook.md")])
        capsys.readouterr()
        main(["--tenant", "globex", "search", "refund"])
        assert "no passages matched" in capsys.readouterr().out


class TestArguments:
    def test_no_subcommand_is_an_error(self):
        with pytest.raises(SystemExit):
            main([])

    def test_unknown_subcommand_is_an_error(self):
        with pytest.raises(SystemExit):
            main(["frobnicate"])

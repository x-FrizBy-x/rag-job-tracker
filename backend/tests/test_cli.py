import json
from contextlib import nullcontext

import pytest
from typer.testing import CliRunner

from jobcopilot import cli
from jobcopilot.store import InMemoryChunkStore
from tests.conftest import SAMPLES
from tests.fakes import HashingEmbedder

runner = CliRunner()


@pytest.fixture
def store(monkeypatch) -> InMemoryChunkStore:
    store = InMemoryChunkStore()
    embedder = HashingEmbedder()
    monkeypatch.setattr(cli, "build_embedder", lambda settings: embedder)
    monkeypatch.setattr(cli, "open_store", lambda settings: nullcontext(store))
    monkeypatch.setenv("EXPERIENCE_BANK_PATH", str(SAMPLES / "experience_bank"))
    cli.get_settings.cache_clear()
    yield store
    cli.get_settings.cache_clear()


def test_check_bank(store):
    result = runner.invoke(cli.app, ["check-bank"])
    assert result.exit_code == 0, result.output
    assert "2 roles, 3 projects" in result.output
    assert "by track:" in result.output


def test_ingest_then_pick_cv_from_file(store):
    result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 0, result.output
    assert "embedded" in result.output

    result = runner.invoke(cli.app, ["pick-cv", str(SAMPLES / "postings" / "ai_en.txt")])
    assert result.exit_code == 0, result.output
    assert "CV: ai-en" in result.output


def test_pick_cv_from_stdin_as_json(store):
    runner.invoke(cli.app, ["ingest"])
    text = (SAMPLES / "postings" / "backend_de.txt").read_text(encoding="utf-8")
    result = runner.invoke(cli.app, ["pick-cv", "--json"], input=text)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert (data["track"], data["language"]) == ("backend", "de")


def test_pick_cv_language_override(store):
    runner.invoke(cli.app, ["ingest"])
    path = str(SAMPLES / "postings" / "backend_de.txt")
    result = runner.invoke(cli.app, ["pick-cv", path, "--lang", "en", "--json"])
    assert json.loads(result.output)["language"] == "en"


def test_pick_cv_before_ingest_fails_helpfully(store):
    result = runner.invoke(cli.app, ["pick-cv", "-"], input="Python developer wanted for APIs")
    assert result.exit_code == 1
    assert "jobcopilot ingest" in result.output


def test_invalid_bank_fails_helpfully(store, tmp_path):
    (tmp_path / "bad.yaml").write_text("roles: [{id: x}]", encoding="utf-8")
    result = runner.invoke(cli.app, ["check-bank", "--bank", str(tmp_path)])
    assert result.exit_code == 1
    assert "bad.yaml" in result.output

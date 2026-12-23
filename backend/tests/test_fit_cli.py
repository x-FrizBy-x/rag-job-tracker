import json
from contextlib import nullcontext
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from jobcopilot import cli
from jobcopilot.ingest import ingest_bank
from jobcopilot.jobs import InMemoryJobStore
from jobcopilot.llm import LLMError
from jobcopilot.store import InMemoryChunkStore
from tests.fakes import FakeLLM, HashingEmbedder, make_posting

runner = CliRunner()
NOW = datetime(2026, 12, 23, tzinfo=UTC)


@pytest.fixture
def stores(monkeypatch, sample_bank, postings_dir):
    embedder = HashingEmbedder()
    chunks = InMemoryChunkStore()
    ingest_bank(sample_bank, embedder, chunks)
    jobs = InMemoryJobStore()
    postings = [
        make_posting(
            source_id=name,
            title=(postings_dir / f"{name}.txt").read_text(encoding="utf-8").splitlines()[0],
            description=(postings_dir / f"{name}.txt").read_text(encoding="utf-8"),
            language=None,
        )
        for name in ("ai_en", "frontend_en", "backend_de")
    ]
    jobs.add(postings, NOW)
    jobs.set_filter_reasons({"test:backend_de": ["location: 'Graz' not allowed"]})
    llm = FakeLLM(answer="Good backend fit; gap: Kubernetes.")  # no strong facts to cite
    monkeypatch.setattr(cli, "build_embedder", lambda settings: embedder)
    monkeypatch.setattr(cli, "build_llm", lambda settings: llm)
    monkeypatch.setattr(cli, "open_store", lambda settings: nullcontext(chunks))
    monkeypatch.setattr(cli, "open_job_store", lambda settings: nullcontext(jobs))
    monkeypatch.setattr(cli, "now", lambda: NOW)
    cli.get_settings.cache_clear()
    yield chunks, jobs, llm
    cli.get_settings.cache_clear()


def test_scores_only_unscored_candidates(stores):
    _, jobs, llm = stores
    result = runner.invoke(cli.app, ["score-jobs"])
    assert result.exit_code == 0, result.output
    assert "Scoring 2 postings with fake-llm" in result.output
    records = {r.id: r for r in jobs.records()}
    assert records["test:ai_en"].fit.reason == llm.answer
    assert records["test:frontend_en"].fit.cv_label == "frontend-en"
    assert records["test:backend_de"].fit is None  # filtered out: not scored
    assert len(llm.calls) == 2

    again = runner.invoke(cli.app, ["score-jobs"])
    assert "Nothing to score" in again.output
    assert len(llm.calls) == 2

    rescored = runner.invoke(cli.app, ["score-jobs", "--rescore", "--no-reason", "--limit", "1"])
    assert "Scoring 1 postings" in rescored.output
    assert len(llm.calls) == 2


def test_list_jobs_sorted_by_fit(stores):
    runner.invoke(cli.app, ["score-jobs", "--no-reason", "--limit", "1"])
    result = runner.invoke(cli.app, ["list-jobs", "--sort", "fit", "--json"])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in result.output.splitlines()]
    assert rows[0]["fit"] is not None and rows[1]["fit"] is None  # unscored last

    runner.invoke(cli.app, ["score-jobs"])
    rows = [
        json.loads(line)
        for line in runner.invoke(
            cli.app, ["list-jobs", "--sort", "fit", "--json"]
        ).output.splitlines()
    ]
    scores = [row["fit"]["score"] for row in rows]
    assert scores == sorted(scores, reverse=True)

    text = runner.invoke(cli.app, ["list-jobs", "--sort", "fit"]).output
    assert "fit 0." in text and "Good backend fit" in text


def test_unknown_sort_fails(stores):
    result = runner.invoke(cli.app, ["list-jobs", "--sort", "salary"])
    assert result.exit_code == 1
    assert "unknown sort" in result.output


def test_llm_failure_keeps_earlier_scores(stores, monkeypatch):
    _, jobs, _ = stores
    failing = FakeLLM()
    answers = iter([None, LLMError("Ollama is down")])

    def complete(system, user):
        error = next(answers)
        if error:
            raise error
        return "ok [1]"

    failing.complete = complete
    monkeypatch.setattr(cli, "build_llm", lambda settings: failing)
    result = runner.invoke(cli.app, ["score-jobs"])
    assert result.exit_code == 1
    assert "Ollama is down" in result.output and "1 postings were scored" in result.output
    assert sum(r.fit is not None for r in jobs.records()) == 1


def test_needs_an_ingested_bank(stores):
    chunks, _, _ = stores
    chunks.delete([chunk_id for chunk_id in chunks.existing_hashes()])
    result = runner.invoke(cli.app, ["score-jobs"])
    assert result.exit_code == 1
    assert "jobcopilot ingest" in result.output

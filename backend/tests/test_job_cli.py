import json
from contextlib import nullcontext
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from jobcopilot import cli
from jobcopilot.jobs import InMemoryJobStore
from jobcopilot.jobs.sources import JobSourceError
from tests.conftest import SAMPLES
from tests.fakes import HashingEmbedder, make_posting

runner = CliRunner()


class FakeSource:
    def __init__(self, name: str, postings=None, error: str | None = None) -> None:
        self.name = name
        self.postings = postings or []
        self.error = error

    def fetch(self, is_known=None):
        self.is_known = is_known
        if self.error:
            raise JobSourceError(self.error)
        return self.postings


@pytest.fixture
def job_store(monkeypatch) -> InMemoryJobStore:
    store = InMemoryJobStore()
    monkeypatch.setattr(cli, "build_embedder", lambda settings: HashingEmbedder())
    monkeypatch.setattr(cli, "open_job_store", lambda settings: nullcontext(store))
    monkeypatch.setattr(cli, "now", lambda: datetime(2026, 12, 19, tzinfo=UTC))
    monkeypatch.setenv("JOB_FILTERS_PATH", str(SAMPLES / "job_filters.yaml"))
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    monkeypatch.delenv("KARRIERE_SEARCHES", raising=False)
    monkeypatch.delenv("DEVJOBS_CATEGORIES", raising=False)
    cli.get_settings.cache_clear()
    yield store
    cli.get_settings.cache_clear()


def _use_sources(monkeypatch, *sources: FakeSource) -> list[list[str]]:
    requested: list[list[str]] = []

    def build(settings, names):
        requested.append(names)
        return list(sources)

    monkeypatch.setattr(cli, "build_sources", build)
    return requested


def test_fetch_jobs_reports_filters_and_duplicates(job_store, monkeypatch):
    postings = [
        make_posting(source_id="1"),
        make_posting(source_id="2"),  # exact repost
        make_posting(source_id="3", title="Werkstudent Backend (m/w/d)"),
    ]
    requested = _use_sources(monkeypatch, FakeSource("fake", postings))

    result = runner.invoke(cli.app, ["fetch-jobs"])

    assert result.exit_code == 0, result.output
    assert requested == [["arbeitnow"]]  # Adzuna is off without keys
    assert "fake: 3 postings" in result.output
    assert "filtered out 1 (title=1)" in result.output
    assert "duplicates 1" in result.output
    assert "new candidates 1" in result.output


def test_fetch_jobs_survives_one_failing_source(job_store, monkeypatch):
    _use_sources(monkeypatch, FakeSource("down", error="boom"), FakeSource("up", [make_posting()]))
    result = runner.invoke(cli.app, ["fetch-jobs", "-s", "arbeitnow", "-s", "adzuna"])
    assert result.exit_code == 0, result.output
    assert "Warning: boom" in result.output
    assert "new candidates 1" in result.output


def test_fetch_jobs_fails_when_every_source_fails(job_store, monkeypatch):
    _use_sources(monkeypatch, FakeSource("down", error="boom"))
    result = runner.invoke(cli.app, ["fetch-jobs"])
    assert result.exit_code == 1
    assert "no source could be fetched" in result.output


def test_adzuna_without_keys_fails_helpfully(job_store):
    result = runner.invoke(cli.app, ["fetch-jobs", "-s", "adzuna"])
    assert result.exit_code == 1
    assert "ADZUNA_APP_ID" in result.output


def test_add_job_from_stdin_then_list(job_store):
    text = (SAMPLES / "postings" / "backend_de.txt").read_text(encoding="utf-8")
    args = ["add-job", "https://example.com/job/7", "--title", "Backend-Entwickler (m/w/d)"]
    args += ["--company", "Elbwerk AG", "--location", "Hamburg"]

    result = runner.invoke(cli.app, args, input=text)
    assert result.exit_code == 0, result.output
    assert "as candidate" in result.output

    again = runner.invoke(cli.app, args, input=text)
    assert "Already stored" in again.output

    listed = runner.invoke(cli.app, ["list-jobs", "--json"])
    assert listed.exit_code == 0, listed.output
    rows = [json.loads(line) for line in listed.stdout.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["status"] == "candidate"
    assert rows[0]["posting"]["language"] == "de"


def test_list_jobs_shows_drop_reasons(job_store, monkeypatch):
    _use_sources(monkeypatch, FakeSource("fake", [make_posting(location="Wien")]))
    runner.invoke(cli.app, ["fetch-jobs"])
    result = runner.invoke(cli.app, ["list-jobs", "--status", "filtered"])
    assert result.exit_code == 0, result.output
    assert "dropped: location: 'Wien' not allowed" in result.output


def test_refilter_jobs(job_store, monkeypatch, tmp_path):
    _use_sources(monkeypatch, FakeSource("fake", [make_posting(location="Wien")]))
    runner.invoke(cli.app, ["fetch-jobs"])
    filters = tmp_path / "filters.yaml"
    filters.write_text("locations: [Wien]\n", encoding="utf-8")
    monkeypatch.setenv("JOB_FILTERS_PATH", str(filters))
    cli.get_settings.cache_clear()

    result = runner.invoke(cli.app, ["refilter-jobs"])
    assert result.exit_code == 0, result.output
    assert "new candidates 1" in result.output


def test_list_jobs_rejects_unknown_status(job_store):
    result = runner.invoke(cli.app, ["list-jobs", "--status", "nope"])
    assert result.exit_code == 1


@pytest.mark.parametrize(("source", "variable"), [("karriere", "KARRIERE"), ("devjobs", "DEVJOBS")])
def test_scraper_without_searches_fails_helpfully(job_store, source, variable):
    result = runner.invoke(cli.app, ["fetch-jobs", "-s", source])
    assert result.exit_code == 1
    assert variable in result.output


def test_configured_scrapers_join_the_defaults(job_store, monkeypatch):
    monkeypatch.setenv("KARRIERE_SEARCHES", "python/wien, fastapi/wien")
    monkeypatch.setenv("DEVJOBS_CATEGORIES", "python-wien")
    cli.get_settings.cache_clear()
    settings = cli.get_settings()
    assert settings.default_sources() == ["arbeitnow", "karriere", "devjobs"]
    assert settings.karriere_search_list == ["python/wien", "fastapi/wien"]
    names = [s.name for s in cli.build_sources(settings, settings.default_sources())]
    assert names == ["arbeitnow", "karriere", "devjobs"]


def test_fetch_jobs_tells_sources_which_jobs_are_stored(job_store, monkeypatch):
    first = FakeSource("fake", [make_posting(source_id="1")])
    _use_sources(monkeypatch, first)
    runner.invoke(cli.app, ["fetch-jobs"])
    assert first.is_known("test:1") is True
    assert first.is_known("test:2") is False

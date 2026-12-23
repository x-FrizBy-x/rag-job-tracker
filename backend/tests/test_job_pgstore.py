"""Job store against the Docker Postgres, in a throwaway schema."""

from datetime import UTC, datetime

import pytest

from jobcopilot.jobs import DedupConfig, FilterConfig, JobStatus, collect_postings
from tests.fakes import HashingEmbedder, make_posting

pytestmark = pytest.mark.db

NOW = datetime(2026, 12, 19, tzinfo=UTC)


@pytest.fixture
def job_store(database_url):
    from jobcopilot.jobs.pgstore import PgJobStore

    with PgJobStore(database_url) as store:
        yield store


def test_collect_round_trip(job_store):
    embedder = HashingEmbedder(dim=1024)
    postings = [
        make_posting(source_id="1", tags=["Python"], employment_types=["Full Time"]),
        make_posting(source_id="2", title="Backend Developer (f/m/d)"),
        make_posting(source_id="3", location="Wien", remote=None, posted_at=None),
    ]
    report = collect_postings(
        postings, job_store, embedder, FilterConfig(locations=["Hamburg"]), DedupConfig(), NOW
    )
    assert (report.filtered, report.duplicates, report.candidates) == (1, 1, 1)

    records = {r.id: r for r in job_store.records()}
    assert records["test:1"].status == JobStatus.CANDIDATE
    assert records["test:1"].posting == postings[0]
    assert records["test:1"].embedded
    assert records["test:2"].duplicate_of == "test:1"
    assert records["test:3"].filter_reasons == ["location: 'Wien' not allowed"]
    assert not records["test:3"].embedded
    assert job_store.known_ids(["test:1", "test:9"]) == {"test:1"}

    # nearest never returns duplicates
    hits = job_store.nearest(embedder.embed([postings[0].embedding_text])[0], k=5)
    assert [record.id for record, _ in hits] == ["test:1"]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)

    # inserting a known id again is a no-op
    job_store.add([make_posting(source_id="1", title="Changed")], fetched_at=NOW)
    assert job_store.records(["test:1"])[0].posting.title == postings[0].title


def test_fit_round_trip(job_store):
    from jobcopilot.jobs.models import FitEvidence, FitGap, FitResult
    from jobcopilot.models import Language, Track

    job_store.add([make_posting(source_id="9")], NOW)
    fit = FitResult(
        score=0.61,
        track=Track.AI,
        language=Language.DE,
        track_scores={Track.AI: 0.61, Track.BACKEND: 0.5, Track.FRONTEND: 0.4},
        evidence=[FitEvidence(segment="RAG", chunk_id="c1", fact="Built RAG", similarity=0.8)],
        gaps=[FitGap(segment="Kubernetes", similarity=0.2)],
        reason="Fits [1].",
        embedding_model="bge-m3",
        llm_model="qwen3.5:9b",
        scored_at=NOW,
    )
    assert job_store.records(["test:9"])[0].fit is None
    job_store.set_fit({"test:9": fit})
    assert job_store.records(["test:9"])[0].fit == fit

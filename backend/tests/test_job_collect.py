from datetime import UTC, datetime

import pytest

from jobcopilot.jobs import (
    DedupConfig,
    FilterConfig,
    InMemoryJobStore,
    JobStatus,
    collect_postings,
    refilter,
)
from tests.fakes import HashingEmbedder, make_posting

NOW = datetime(2026, 12, 19, tzinfo=UTC)
DEDUP = DedupConfig()


@pytest.fixture
def store() -> InMemoryJobStore:
    return InMemoryJobStore()


def _statuses(store: InMemoryJobStore) -> dict[str, JobStatus]:
    return {r.id: r.status for r in store.records()}


def test_filters_dedup_and_report(store):
    embedder = HashingEmbedder()
    original = make_posting(source_id="1")
    repost = make_posting(source_id="2", title="Backend Developer (f/m/d)")
    munich = make_posting(source_id="3", location="München", title="Data Engineer")
    other = make_posting(
        source_id="4",
        title="Frontend Developer",
        company="Elbwerk AG",
        description="React and TypeScript for our customer portal, design systems, testing.",
    )
    filters = FilterConfig(locations=["Hamburg"])

    postings = [original, repost, munich, other]
    report = collect_postings(postings, store, embedder, filters, DEDUP, NOW)

    assert (report.fetched, report.new, report.known) == (4, 4, 0)
    assert report.filtered == 1 and report.filter_rules == {"location": 1}
    assert report.duplicates == 1
    assert report.candidates == 2
    assert _statuses(store) == {
        "test:1": JobStatus.CANDIDATE,
        "test:2": JobStatus.DUPLICATE,
        "test:3": JobStatus.FILTERED,
        "test:4": JobStatus.CANDIDATE,
    }
    duplicate = store.records(["test:2"])[0]
    assert duplicate.duplicate_of == "test:1"
    assert duplicate.duplicate_similarity is not None and duplicate.duplicate_similarity > 0.85
    # Filtered postings are not embedded: that's the expensive step.
    assert [len(call) for call in embedder.calls] == [3]


def test_refetch_skips_known_postings(store):
    embedder = HashingEmbedder()
    posting = make_posting()
    collect_postings([posting], store, embedder, FilterConfig(), DEDUP, NOW)
    report = collect_postings([posting, posting], store, embedder, FilterConfig(), DEDUP, NOW)
    assert (report.fetched, report.new, report.known, report.candidates) == (2, 0, 1, 0)
    assert len(embedder.calls) == 1


def test_duplicate_of_a_stored_posting_from_an_earlier_run(store):
    embedder = HashingEmbedder()
    collect_postings([make_posting(source_id="old")], store, embedder, FilterConfig(), DEDUP, NOW)
    report = collect_postings(
        [make_posting(source="other", source_id="new")],
        store,
        embedder,
        FilterConfig(),
        DEDUP,
        NOW,
    )
    assert report.duplicates == 1
    assert store.records(["other:new"])[0].duplicate_of == "test:old"


def test_refilter_applies_new_rules_and_embeds_newly_passing(store):
    embedder = HashingEmbedder()
    hamburg = make_posting(source_id="1")
    berlin = make_posting(
        source_id="2", location="Berlin", company="Elbwerk AG", title="ML Engineer"
    )
    collect_postings(
        [hamburg, berlin], store, embedder, FilterConfig(locations=["Hamburg"]), DEDUP, NOW
    )
    assert _statuses(store)["test:2"] == JobStatus.FILTERED

    report = refilter(store, embedder, FilterConfig(locations=["Berlin"]), DEDUP, NOW)

    assert report.known == 2 and report.filtered == 1 and report.candidates == 1
    assert _statuses(store) == {"test:1": JobStatus.FILTERED, "test:2": JobStatus.CANDIDATE}
    assert embedder.calls[-1] == [berlin.embedding_text]  # only the newly passing one

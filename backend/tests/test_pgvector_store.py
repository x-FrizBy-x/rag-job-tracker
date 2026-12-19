"""Integration tests against the Docker Postgres. Each run uses a throwaway schema."""

import pytest

from jobcopilot.ingest import ingest_bank
from jobcopilot.models import Track
from jobcopilot.picker import CvPicker
from tests.fakes import HashingEmbedder

pytestmark = pytest.mark.db


@pytest.fixture
def store(database_url):
    from jobcopilot.store.pgvector import PgVectorChunkStore

    with PgVectorChunkStore(database_url) as store:
        yield store


def test_ingest_search_and_reingest(store, sample_bank):
    embedder = HashingEmbedder(dim=1024)
    first = ingest_bank(sample_bank, embedder, store)
    assert store.count() == first.total

    second = ingest_bank(sample_bank, embedder, store)
    assert second.embedded == 0 and second.deleted == 0

    query = embedder.embed(["React TypeScript components"])[0]
    hits = store.search(query, k=3, track=Track.FRONTEND)
    assert len(hits) == 3
    assert all(Track.FRONTEND in h.chunk.tracks for h in hits)
    assert hits[0].similarity >= hits[-1].similarity


def test_picker_on_pgvector(store, sample_bank, postings_dir):
    embedder = HashingEmbedder(dim=1024)
    ingest_bank(sample_bank, embedder, store)
    text = (postings_dir / "frontend_en.txt").read_text(encoding="utf-8")
    assert CvPicker(embedder, store).pick(text).track == Track.FRONTEND


def test_delete(store, sample_bank):
    embedder = HashingEmbedder(dim=1024)
    ingest_bank(sample_bank, embedder, store)
    some_id = next(iter(store.existing_hashes()))
    store.delete([some_id])
    assert some_id not in store.existing_hashes()


def test_writes_are_committed(database_url, sample_bank):
    from jobcopilot.store.pgvector import PgVectorChunkStore

    with PgVectorChunkStore(database_url) as writer:
        report = ingest_bank(sample_bank, HashingEmbedder(dim=1024), writer)
    with PgVectorChunkStore(database_url) as reader:
        assert reader.count() == report.total


def test_tables_live_in_the_throwaway_schema(database_url):
    """Regression: migrations once found public.alembic_version via the search_path,
    skipped the test schema, and the tests wrote to the real tables in public."""
    import psycopg

    with psycopg.connect(database_url) as conn:
        schema, chunks, jobs = conn.execute(
            "SELECT current_schema(), to_regclass(current_schema() || '.experience_chunks'), "
            "to_regclass(current_schema() || '.job_postings')"
        ).fetchone()
    assert schema.startswith("test_")
    assert chunks is not None and jobs is not None

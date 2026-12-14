"""Integration tests against the Docker Postgres. Each run uses a throwaway schema."""

import uuid
from urllib.parse import quote

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from jobcopilot.config import REPO_ROOT, get_settings, psycopg_url
from jobcopilot.ingest import ingest_bank
from jobcopilot.models import Track
from jobcopilot.picker import CvPicker
from tests.fakes import HashingEmbedder

pytestmark = pytest.mark.db


@pytest.fixture
def database_url(monkeypatch):
    base_url = psycopg_url(get_settings().database_url)
    try:
        admin = psycopg.connect(base_url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not reachable (docker compose up -d)")

    schema = f"test_{uuid.uuid4().hex[:12]}"
    admin.execute(f'CREATE SCHEMA "{schema}"')
    separator = "&" if "?" in base_url else "?"
    url = f"{base_url}{separator}options={quote(f'-csearch_path={schema},public')}"

    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    command.upgrade(Config(str(REPO_ROOT / "backend" / "alembic.ini")), "head")
    yield url

    get_settings.cache_clear()
    admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    admin.close()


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

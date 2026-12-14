from jobcopilot.bank.chunking import chunk_bank
from jobcopilot.bank.loader import merge_bank_files, parse_bank_file
from jobcopilot.ingest import ingest_bank
from jobcopilot.store import InMemoryChunkStore


def _bank(skills: list[str]):
    return merge_bank_files([parse_bank_file({"skills": [{"name": s} for s in skills]})])


def test_first_ingest_embeds_everything(sample_bank, embedder):
    store = InMemoryChunkStore()
    report = ingest_bank(sample_bank, embedder, store)
    total = len(chunk_bank(sample_bank))
    assert report.model_dump() == {"total": total, "embedded": total, "unchanged": 0, "deleted": 0}
    assert store.count() == total


def test_reingest_only_embeds_changes_and_removes_stale(embedder):
    store = InMemoryChunkStore()
    ingest_bank(_bank(["Python", "React", "Docker"]), embedder, store)
    embedder.calls.clear()

    report = ingest_bank(_bank(["Python", "Docker", "Rust"]), embedder, store)

    assert report.embedded == 1
    assert report.unchanged == 2
    assert report.deleted == 1
    assert embedder.calls == [["Skill: Rust"]]
    assert set(store.existing_hashes()) == {"skill:python:en", "skill:docker:en", "skill:rust:en"}


def test_unchanged_bank_embeds_nothing(sample_bank, embedder):
    store = InMemoryChunkStore()
    ingest_bank(sample_bank, embedder, store)
    embedder.calls.clear()
    report = ingest_bank(sample_bank, embedder, store)
    assert report.embedded == 0
    assert embedder.calls == []

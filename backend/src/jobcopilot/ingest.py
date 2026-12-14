"""Embed the experience bank into a chunk store, re-embedding only what changed."""

from pydantic import BaseModel

from jobcopilot.bank import chunk_bank
from jobcopilot.bank.schema import ExperienceBank
from jobcopilot.embeddings import Embedder
from jobcopilot.store.base import ChunkStore


class IngestReport(BaseModel):
    total: int
    embedded: int
    unchanged: int
    deleted: int


def ingest_bank(bank: ExperienceBank, embedder: Embedder, store: ChunkStore) -> IngestReport:
    chunks = chunk_bank(bank)
    existing = store.existing_hashes()

    hashes = {chunk.id: chunk.content_hash(embedder.model) for chunk in chunks}
    changed = [chunk for chunk in chunks if existing.get(chunk.id) != hashes[chunk.id]]
    if changed:
        vectors = embedder.embed([chunk.embedding_text for chunk in changed])
        store.upsert(changed, vectors, [hashes[c.id] for c in changed], embedder.model)

    stale = sorted(set(existing) - set(hashes))
    store.delete(stale)

    return IngestReport(
        total=len(chunks),
        embedded=len(changed),
        unchanged=len(chunks) - len(changed),
        deleted=len(stale),
    )

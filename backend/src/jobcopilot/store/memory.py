"""In-memory chunk store, for tests and quick experiments without Postgres."""

import math
from collections.abc import Sequence

from jobcopilot.models import Chunk, SearchHit, Track


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class InMemoryChunkStore:
    def __init__(self) -> None:
        self._rows: dict[str, tuple[Chunk, list[float], str]] = {}

    def existing_hashes(self) -> dict[str, str]:
        return {chunk_id: row[2] for chunk_id, row in self._rows.items()}

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        hashes: Sequence[str],
        embedding_model: str,
    ) -> None:
        for chunk, vector, content_hash in zip(chunks, vectors, hashes, strict=True):
            self._rows[chunk.id] = (chunk, list(vector), content_hash)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for chunk_id in chunk_ids:
            self._rows.pop(chunk_id, None)

    def count(self) -> int:
        return len(self._rows)

    def search(
        self, vector: Sequence[float], k: int = 5, track: Track | None = None
    ) -> list[SearchHit]:
        hits = [
            SearchHit(chunk=chunk, similarity=cosine_similarity(vector, stored))
            for chunk, stored, _ in self._rows.values()
            if track is None or track in chunk.tracks
        ]
        hits.sort(key=lambda hit: (-hit.similarity, hit.chunk.id))
        return hits[:k]

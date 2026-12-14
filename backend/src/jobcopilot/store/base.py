"""Storage interface for embedded experience chunks."""

from collections.abc import Sequence
from typing import Protocol

from jobcopilot.models import Chunk, SearchHit, Track


class ChunkStore(Protocol):
    def existing_hashes(self) -> dict[str, str]:
        """Map of chunk id to the content hash it was embedded with."""
        ...

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        hashes: Sequence[str],
        embedding_model: str,
    ) -> None: ...

    def delete(self, chunk_ids: Sequence[str]) -> None: ...

    def count(self) -> int: ...

    def search(
        self, vector: Sequence[float], k: int = 5, track: Track | None = None
    ) -> list[SearchHit]:
        """Nearest chunks by cosine similarity, optionally only those tagged with `track`."""
        ...

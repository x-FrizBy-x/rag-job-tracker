"""Embedding providers. Code depends on the `Embedder` protocol only."""

from collections.abc import Sequence
from typing import Protocol

import httpx


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text, in order."""
        ...


class EmbeddingError(RuntimeError):
    pass


class OllamaEmbedder:
    """Embeddings from a local Ollama server (`/api/embed`)."""

    def __init__(
        self,
        model: str,
        dim: int,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 120.0,
        batch_size: int = 32,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors += self._embed_batch(batch)
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            response = self._client.post("/api/embed", json={"model": self.model, "input": batch})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"Ollama embedding request failed ({exc}). Is Ollama running and is "
                f"'{self.model}' pulled (`ollama pull {self.model}`)?"
            ) from exc
        embeddings = response.json().get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise EmbeddingError("Ollama returned an unexpected embedding payload")
        for vector in embeddings:
            if len(vector) != self.dim:
                raise EmbeddingError(
                    f"model '{self.model}' returned {len(vector)} dimensions, "
                    f"expected {self.dim} (EMBEDDING_DIM)"
                )
        return embeddings

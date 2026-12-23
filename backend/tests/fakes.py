"""Test doubles. No Ollama, network or API keys needed."""

import hashlib
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from jobcopilot.jobs.models import JobPosting

_TOKEN = re.compile(r"[a-z0-9äöüß+#.]+")


class HashingEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 256, model: str = "fake-hashing") -> None:
        self.dim = dim
        self.model = model
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            token = token.strip(".")
            if len(token) < 2:
                continue
            digest = hashlib.md5(token.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


def make_posting(**overrides) -> JobPosting:
    """A valid posting; override any field."""
    fields = {
        "source": "test",
        "source_id": "1",
        "title": "Backend Developer (m/w/d)",
        "company": "Nordlicht Software GmbH",
        "location": "Hamburg",
        "remote": False,
        "url": "https://example.com/jobs/1",
        "description": "We build logistics software. You write Python services with FastAPI "
        "and PostgreSQL, and you care about tests and clean APIs.",
        "posted_at": datetime(2026, 12, 15, tzinfo=UTC),
    }
    fields.update(overrides)
    return JobPosting(**fields)


class FakeLLM:
    """Records prompts and returns a canned answer, or raises `error`."""

    def __init__(self, answer: str = "Strong match [1]; gap: Kubernetes.", error=None) -> None:
        self.model = "fake-llm"
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.error:
            raise self.error
        return self.answer

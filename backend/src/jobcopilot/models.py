"""Shared domain models."""

import hashlib
from enum import StrEnum

from pydantic import BaseModel, Field


class Track(StrEnum):
    """CV versions the user maintains."""

    BACKEND = "backend"
    AI = "ai"
    FRONTEND = "frontend"


class Language(StrEnum):
    EN = "en"
    DE = "de"


class ChunkKind(StrEnum):
    ROLE_BULLET = "role_bullet"
    PROJECT_SUMMARY = "project_summary"
    PROJECT_BULLET = "project_bullet"
    EDUCATION = "education"
    SKILL = "skill"


class Chunk(BaseModel):
    """One retrievable fact from the experience bank, in one language."""

    id: str
    kind: ChunkKind
    text: str
    context: str = Field(description="Where the fact comes from, e.g. role title and organisation.")
    language: Language
    tracks: list[Track]
    skills: list[str] = Field(default_factory=list)
    role: str | None = None
    organisation: str | None = None
    project: str | None = None
    start: str | None = None
    end: str | None = None

    @property
    def embedding_text(self) -> str:
        return f"{self.context}: {self.text}"

    def content_hash(self, embedding_model: str) -> str:
        """Changes whenever the embedding would change."""
        payload = f"{embedding_model}\n{self.embedding_text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SearchHit(BaseModel):
    chunk: Chunk
    similarity: float = Field(description="Cosine similarity, higher is closer.")

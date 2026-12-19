"""Job postings and their stored state."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from jobcopilot.models import Language
from jobcopilot.picker.language import detect_language

# Only the start of a posting goes into its embedding. Adzuna returns ~500-character
# snippets, so comparing a full Arbeitnow description against a snippet works better
# when both are cut to a similar length. Title and company carry most of the signal.
EMBEDDING_TEXT_CHARS = 1500


class JobPosting(BaseModel):
    """A posting as fetched from a source, with plain-text description."""

    source: str
    source_id: str
    title: str
    company: str
    location: str = ""
    remote: bool | None = Field(default=None, description="None when the source doesn't say.")
    url: str
    description: str
    tags: list[str] = Field(default_factory=list)
    employment_types: list[str] = Field(default_factory=list)
    posted_at: datetime | None = None
    language: Language | None = Field(default=None, description="Detected if not given.")

    @model_validator(mode="after")
    def _detect_language(self) -> "JobPosting":
        if self.language is None:
            self.language = detect_language(f"{self.title}\n{self.description}").language
        return self

    @property
    def id(self) -> str:
        return f"{self.source}:{self.source_id}"

    @property
    def embedding_text(self) -> str:
        where = f" · {self.location}" if self.location else ""
        text = f"{self.title}\n{self.company}{where}\n\n{self.description}"
        return text[:EMBEDDING_TEXT_CHARS]


class JobStatus(StrEnum):
    CANDIDATE = "candidate"
    FILTERED = "filtered"
    DUPLICATE = "duplicate"


class JobRecord(BaseModel):
    """A stored posting plus what the hard filters and dedup decided about it."""

    posting: JobPosting
    fetched_at: datetime
    filter_reasons: list[str] = Field(
        default_factory=list, description="Empty means the posting passes every hard rule."
    )
    duplicate_of: str | None = None
    duplicate_similarity: float | None = None
    embedded: bool = False

    @property
    def id(self) -> str:
        return self.posting.id

    @property
    def status(self) -> JobStatus:
        if self.duplicate_of:
            return JobStatus.DUPLICATE
        if self.filter_reasons:
            return JobStatus.FILTERED
        return JobStatus.CANDIDATE

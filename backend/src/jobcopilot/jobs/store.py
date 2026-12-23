"""Storage for fetched postings. Postgres in the app, in-memory in tests."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol

from jobcopilot.jobs.models import FitResult, JobPosting, JobRecord
from jobcopilot.store.memory import cosine_similarity


class JobStore(Protocol):
    def known_ids(self, ids: Sequence[str]) -> set[str]:
        """The subset of `ids` already stored."""
        ...

    def add(self, postings: Sequence[JobPosting], fetched_at: datetime) -> None:
        """Insert new postings. Ids that already exist are left untouched."""
        ...

    def records(self, ids: Sequence[str] | None = None) -> list[JobRecord]:
        """Stored records (all, or the given ids), newest posting first."""
        ...

    def set_filter_reasons(self, reasons: Mapping[str, Sequence[str]]) -> None: ...

    def set_embeddings(
        self, ids: Sequence[str], vectors: Sequence[Sequence[float]], embedding_model: str
    ) -> None: ...

    def mark_duplicates(self, duplicates: Mapping[str, tuple[str, float]]) -> None:
        """`duplicates[id] = (original id, similarity)`."""
        ...

    def nearest(self, vector: Sequence[float], k: int = 5) -> list[tuple[JobRecord, float]]:
        """Closest embedded postings that are not duplicates themselves, by cosine."""
        ...

    def set_fit(self, fits: Mapping[str, FitResult]) -> None:
        """Store (or replace) each posting's fit result."""
        ...


def _sort_key(record: JobRecord) -> tuple[float, str]:
    posted = record.posting.posted_at or record.fetched_at
    return (-posted.timestamp(), record.id)


class InMemoryJobStore:
    def __init__(self) -> None:
        self._records: dict[str, JobRecord] = {}
        self._vectors: dict[str, list[float]] = {}

    def known_ids(self, ids: Sequence[str]) -> set[str]:
        return {i for i in ids if i in self._records}

    def add(self, postings: Sequence[JobPosting], fetched_at: datetime) -> None:
        for posting in postings:
            if posting.id not in self._records:
                self._records[posting.id] = JobRecord(posting=posting, fetched_at=fetched_at)

    def records(self, ids: Sequence[str] | None = None) -> list[JobRecord]:
        selected = (
            self._records.values()
            if ids is None
            else [self._records[i] for i in ids if i in self._records]
        )
        return sorted((r.model_copy(deep=True) for r in selected), key=_sort_key)

    def set_filter_reasons(self, reasons: Mapping[str, Sequence[str]]) -> None:
        for job_id, job_reasons in reasons.items():
            self._records[job_id].filter_reasons = list(job_reasons)

    def set_embeddings(
        self, ids: Sequence[str], vectors: Sequence[Sequence[float]], embedding_model: str
    ) -> None:
        for job_id, vector in zip(ids, vectors, strict=True):
            self._vectors[job_id] = list(vector)
            self._records[job_id].embedded = True

    def mark_duplicates(self, duplicates: Mapping[str, tuple[str, float]]) -> None:
        for job_id, (original, similarity) in duplicates.items():
            self._records[job_id].duplicate_of = original
            self._records[job_id].duplicate_similarity = similarity

    def nearest(self, vector: Sequence[float], k: int = 5) -> list[tuple[JobRecord, float]]:
        scored = [
            (self._records[job_id], cosine_similarity(vector, stored))
            for job_id, stored in self._vectors.items()
            if self._records[job_id].duplicate_of is None
        ]
        scored.sort(key=lambda item: (-item[1], item[0].id))
        return [(record.model_copy(deep=True), sim) for record, sim in scored[:k]]

    def set_fit(self, fits: Mapping[str, FitResult]) -> None:
        for job_id, fit in fits.items():
            self._records[job_id].fit = fit.model_copy(deep=True)

"""Store fetched postings, apply the hard filters, and remove duplicates.

Order: insert new postings -> hard filters (cheap, plain code) -> embed only the
postings that pass -> compare each one with what is stored and with the earlier ones
in this batch. The first posting seen is kept; later copies point at it.
"""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, Field

from jobcopilot.embeddings import Embedder
from jobcopilot.jobs.dedup import DedupConfig, is_duplicate
from jobcopilot.jobs.filters import FilterConfig, reason_rule
from jobcopilot.jobs.models import JobPosting, JobRecord
from jobcopilot.jobs.store import JobStore
from jobcopilot.store.memory import cosine_similarity

_NEIGHBOURS = 5


class CollectReport(BaseModel):
    fetched: int = 0
    new: int = 0
    known: int = 0
    filtered: int = 0
    filter_rules: dict[str, int] = Field(
        default_factory=dict, description="How many postings each rule dropped."
    )
    duplicates: int = 0
    candidates: int = 0


def collect_postings(
    postings: Sequence[JobPosting],
    store: JobStore,
    embedder: Embedder,
    filters: FilterConfig,
    dedup: DedupConfig,
    now: datetime,
) -> CollectReport:
    unique = list({p.id: p for p in postings}.values())  # pages can overlap
    known = store.known_ids([p.id for p in unique])
    new = [p for p in unique if p.id not in known]
    store.add(new, fetched_at=now)

    report = CollectReport(fetched=len(postings), new=len(new), known=len(known))
    passing = _apply_filters(store.records([p.id for p in new]), store, filters, now, report)
    report.duplicates = _embed_and_dedup(passing, store, embedder, dedup)
    report.candidates = len(passing) - report.duplicates
    return report


def refilter(
    store: JobStore,
    embedder: Embedder,
    filters: FilterConfig,
    dedup: DedupConfig,
    now: datetime,
) -> CollectReport:
    """Re-run the hard filters on every stored posting, e.g. after editing the config.

    Postings that pass for the first time are embedded and checked for duplicates.
    Earlier duplicate decisions stand.
    """
    records = [r for r in store.records() if r.duplicate_of is None]
    report = CollectReport(known=len(records))
    passing = _apply_filters(records, store, filters, now, report)
    report.duplicates = _embed_and_dedup(
        [r for r in passing if not r.embedded], store, embedder, dedup
    )
    report.candidates = len(passing) - report.duplicates
    return report


def _apply_filters(
    records: list[JobRecord],
    store: JobStore,
    filters: FilterConfig,
    now: datetime,
    report: CollectReport,
) -> list[JobRecord]:
    """Store each record's filter reasons and return the records that pass."""
    reasons = {r.id: filters.check(r.posting, now) for r in records}
    store.set_filter_reasons(reasons)
    rules: Counter[str] = Counter()
    for job_reasons in reasons.values():
        rules.update({reason_rule(reason) for reason in job_reasons})
    report.filtered = sum(1 for r in reasons.values() if r)
    report.filter_rules = dict(rules.most_common())
    return [r for r in records if not reasons[r.id]]


def _embed_and_dedup(
    records: list[JobRecord], store: JobStore, embedder: Embedder, dedup: DedupConfig
) -> int:
    if not records:
        return 0
    vectors = embedder.embed([r.posting.embedding_text for r in records])

    duplicates: dict[str, tuple[str, float]] = {}
    kept: list[tuple[JobRecord, list[float]]] = []
    for record, vector in zip(records, vectors, strict=True):
        candidates = store.nearest(vector, k=_NEIGHBOURS)  # stored before this batch
        candidates += [(other, cosine_similarity(vector, v)) for other, v in kept]
        candidates.sort(key=lambda item: -item[1])
        original = next(
            (
                (other, sim)
                for other, sim in candidates
                if is_duplicate(record.posting, other.posting, sim, dedup)
            ),
            None,
        )
        if original:
            duplicates[record.id] = (original[0].id, round(original[1], 4))
        else:
            kept.append((record, vector))

    # Embeddings are saved only now, so `nearest` above never saw this batch.
    store.set_embeddings([r.id for r in records], vectors, embedder.model)
    store.mark_duplicates(duplicates)
    return len(duplicates)

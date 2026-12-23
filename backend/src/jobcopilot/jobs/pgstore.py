"""Job store backed by PostgreSQL + pgvector. The schema is created by Alembic."""

from collections.abc import Mapping, Sequence
from datetime import datetime

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from jobcopilot.config import psycopg_url
from jobcopilot.jobs.models import FitResult, JobPosting, JobRecord

_COLUMNS = (
    "id, source, source_id, title, company, location, remote, url, description, tags, "
    "employment_types, language, posted_at, fetched_at, filter_reasons, duplicate_of, "
    "duplicate_similarity, embedding IS NOT NULL AS embedded, fit"
)
_ORDER = "ORDER BY coalesce(posted_at, fetched_at) DESC, id"


def _row_to_record(row: dict) -> JobRecord:
    posting = JobPosting(
        source=row["source"],
        source_id=row["source_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"],
        remote=row["remote"],
        url=row["url"],
        description=row["description"],
        tags=row["tags"],
        employment_types=row["employment_types"],
        posted_at=row["posted_at"],
        language=row["language"],
    )
    return JobRecord(
        posting=posting,
        fetched_at=row["fetched_at"],
        filter_reasons=row["filter_reasons"],
        duplicate_of=row["duplicate_of"],
        duplicate_similarity=row["duplicate_similarity"],
        embedded=row["embedded"],
        fit=FitResult.model_validate(row["fit"]) if row["fit"] else None,
    )


class PgJobStore:
    def __init__(self, database_url: str) -> None:
        self._conn = psycopg.connect(
            psycopg_url(database_url), row_factory=dict_row, autocommit=True
        )
        register_vector(self._conn)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "PgJobStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def known_ids(self, ids: Sequence[str]) -> set[str]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT id FROM job_postings WHERE id = ANY(%s)", (list(ids),))
            return {row["id"] for row in cur.fetchall()}

    def add(self, postings: Sequence[JobPosting], fetched_at: datetime) -> None:
        rows = [
            (
                p.id,
                p.source,
                p.source_id,
                p.title,
                p.company,
                p.location,
                p.remote,
                p.url,
                p.description,
                p.tags,
                p.employment_types,
                p.language.value if p.language else None,
                p.posted_at,
                fetched_at,
            )
            for p in postings
        ]
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO job_postings (
                    id, source, source_id, title, company, location, remote, url,
                    description, tags, employment_types, language, posted_at, fetched_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                rows,
            )

    def records(self, ids: Sequence[str] | None = None) -> list[JobRecord]:
        where = "" if ids is None else "WHERE id = ANY(%(ids)s)"
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT {_COLUMNS} FROM job_postings {where} {_ORDER}",
                {"ids": list(ids) if ids is not None else None},
            )
            return [_row_to_record(row) for row in cur.fetchall()]

    def set_filter_reasons(self, reasons: Mapping[str, Sequence[str]]) -> None:
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                "UPDATE job_postings SET filter_reasons = %s WHERE id = %s",
                [(list(r), job_id) for job_id, r in reasons.items()],
            )

    def set_embeddings(
        self, ids: Sequence[str], vectors: Sequence[Sequence[float]], embedding_model: str
    ) -> None:
        rows = [
            (np.asarray(v, dtype=np.float32), embedding_model, job_id)
            for job_id, v in zip(ids, vectors, strict=True)
        ]
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                "UPDATE job_postings SET embedding = %s, embedding_model = %s WHERE id = %s",
                rows,
            )

    def mark_duplicates(self, duplicates: Mapping[str, tuple[str, float]]) -> None:
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                "UPDATE job_postings SET duplicate_of = %s, duplicate_similarity = %s "
                "WHERE id = %s",
                [(orig, sim, job_id) for job_id, (orig, sim) in duplicates.items()],
            )

    def set_fit(self, fits: Mapping[str, FitResult]) -> None:
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                "UPDATE job_postings SET fit_score = %s, fit = %s WHERE id = %s",
                [
                    (fit.score, Jsonb(fit.model_dump(mode="json")), job_id)
                    for job_id, fit in fits.items()
                ],
            )

    def nearest(self, vector: Sequence[float], k: int = 5) -> list[tuple[JobRecord, float]]:
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS similarity
                FROM job_postings
                WHERE embedding IS NOT NULL AND duplicate_of IS NULL
                ORDER BY embedding <=> %(q)s, id
                LIMIT %(k)s
                """,
                {"q": np.asarray(vector, dtype=np.float32), "k": k},
            )
            return [(_row_to_record(row), float(row["similarity"])) for row in cur.fetchall()]

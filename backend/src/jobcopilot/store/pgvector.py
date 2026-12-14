"""Chunk store backed by PostgreSQL + pgvector. The schema is created by Alembic."""

from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from jobcopilot.config import psycopg_url
from jobcopilot.models import Chunk, SearchHit, Track

_COLUMNS = (
    "id, kind, text, context, language, tracks, skills, role, organisation, project, "
    "start_period, end_period"
)


def _row_to_chunk(row: dict) -> Chunk:
    return Chunk(
        id=row["id"],
        kind=row["kind"],
        text=row["text"],
        context=row["context"],
        language=row["language"],
        tracks=row["tracks"],
        skills=row["skills"],
        role=row["role"],
        organisation=row["organisation"],
        project=row["project"],
        start=row["start_period"],
        end=row["end_period"],
    )


class PgVectorChunkStore:
    def __init__(self, database_url: str) -> None:
        # autocommit: reads don't hold a transaction open, and each `transaction()` block
        # below is a real transaction that commits on exit.
        self._conn = psycopg.connect(
            psycopg_url(database_url), row_factory=dict_row, autocommit=True
        )
        register_vector(self._conn)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "PgVectorChunkStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def existing_hashes(self) -> dict[str, str]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT id, content_hash FROM experience_chunks")
            return {row["id"]: row["content_hash"] for row in cur.fetchall()}

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        hashes: Sequence[str],
        embedding_model: str,
    ) -> None:
        rows = [
            (
                c.id,
                c.kind.value,
                c.text,
                c.context,
                c.language.value,
                [t.value for t in c.tracks],
                c.skills,
                c.role,
                c.organisation,
                c.project,
                c.start,
                c.end,
                h,
                embedding_model,
                np.asarray(v, dtype=np.float32),
            )
            for c, v, h in zip(chunks, vectors, hashes, strict=True)
        ]
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO experience_chunks ({_COLUMNS}, content_hash, embedding_model, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    kind = EXCLUDED.kind, text = EXCLUDED.text, context = EXCLUDED.context,
                    language = EXCLUDED.language, tracks = EXCLUDED.tracks,
                    skills = EXCLUDED.skills, role = EXCLUDED.role,
                    organisation = EXCLUDED.organisation, project = EXCLUDED.project,
                    start_period = EXCLUDED.start_period, end_period = EXCLUDED.end_period,
                    content_hash = EXCLUDED.content_hash,
                    embedding_model = EXCLUDED.embedding_model,
                    embedding = EXCLUDED.embedding, updated_at = now()
                """,
                rows,
            )

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute("DELETE FROM experience_chunks WHERE id = ANY(%s)", (list(chunk_ids),))

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM experience_chunks")
            row = cur.fetchone()
            return int(row["n"]) if row else 0

    def search(
        self, vector: Sequence[float], k: int = 5, track: Track | None = None
    ) -> list[SearchHit]:
        query_vector = np.asarray(vector, dtype=np.float32)
        where = "WHERE %(track)s = ANY(tracks)" if track else ""
        with self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS similarity
                FROM experience_chunks
                {where}
                ORDER BY embedding <=> %(q)s, id
                LIMIT %(k)s
                """,
                {"q": query_vector, "k": k, "track": track.value if track else None},
            )
            return [
                SearchHit(chunk=_row_to_chunk(row), similarity=float(row["similarity"]))
                for row in cur.fetchall()
            ]

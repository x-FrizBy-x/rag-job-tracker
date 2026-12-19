"""job_postings table: fetched postings, filter results, dedup and embeddings

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-19
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Same model and size as experience_chunks (bge-m3), see 0001.
EMBEDDING_DIM = 1024


def upgrade() -> None:
    op.execute(
        f"""
        CREATE TABLE job_postings (
            id                   text PRIMARY KEY,
            source               text NOT NULL,
            source_id            text NOT NULL,
            title                text NOT NULL,
            company              text NOT NULL,
            location             text NOT NULL DEFAULT '',
            remote               boolean,
            url                  text NOT NULL,
            description          text NOT NULL,
            tags                 text[] NOT NULL DEFAULT '{{}}',
            employment_types     text[] NOT NULL DEFAULT '{{}}',
            language             text CHECK (language IN ('en', 'de')),
            posted_at            timestamptz,
            fetched_at           timestamptz NOT NULL,
            filter_reasons       text[] NOT NULL DEFAULT '{{}}',
            duplicate_of         text REFERENCES job_postings (id) ON DELETE SET NULL,
            duplicate_similarity real,
            embedding_model      text,
            embedding            vector({EMBEDDING_DIM}),
            UNIQUE (source, source_id)
        )
        """
    )
    op.execute(
        "CREATE INDEX job_postings_embedding_idx "
        "ON job_postings USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute("CREATE INDEX job_postings_posted_idx ON job_postings (posted_at DESC)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS job_postings")

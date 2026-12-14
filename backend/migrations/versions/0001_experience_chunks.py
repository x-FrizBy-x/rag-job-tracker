"""experience_chunks table with pgvector embeddings

Revision ID: 0001
Revises:
Create Date: 2026-12-14
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# bge-m3 dense vectors. Switching to a model with another size needs a new migration
# (and a re-ingest), so the dimension is pinned here rather than read from settings.
EMBEDDING_DIM = 1024


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        f"""
        CREATE TABLE experience_chunks (
            id              text PRIMARY KEY,
            kind            text NOT NULL,
            text            text NOT NULL,
            context         text NOT NULL,
            language        text NOT NULL CHECK (language IN ('en', 'de')),
            tracks          text[] NOT NULL,
            skills          text[] NOT NULL DEFAULT '{{}}',
            role            text,
            organisation    text,
            project         text,
            start_period    text,
            end_period      text,
            content_hash    text NOT NULL,
            embedding_model text NOT NULL,
            embedding       vector({EMBEDDING_DIM}) NOT NULL,
            updated_at      timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX experience_chunks_embedding_idx "
        "ON experience_chunks USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute("CREATE INDEX experience_chunks_tracks_idx ON experience_chunks USING gin (tracks)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS experience_chunks")

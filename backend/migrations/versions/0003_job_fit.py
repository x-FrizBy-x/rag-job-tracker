"""job_postings: fit score and its evidence, reason and models

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-23
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # fit_score duplicates fit->'score' so ranking can sort and index on a plain column.
    op.execute("ALTER TABLE job_postings ADD COLUMN fit_score real, ADD COLUMN fit jsonb")
    op.execute("CREATE INDEX job_postings_fit_idx ON job_postings (fit_score DESC NULLS LAST)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS job_postings_fit_idx")
    op.execute(
        "ALTER TABLE job_postings DROP COLUMN IF EXISTS fit, DROP COLUMN IF EXISTS fit_score"
    )
